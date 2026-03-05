"""
Phase 2, Step 2.4 — Fusion Network + Multi-Task Heads + Full Model
===================================================================
Combines all 4 encoder branches into the final multimodal architecture:

    CLIP Image (512) + CLIP Text (512) + RoBERTa (768) + BiLSTM (512)
    → Concatenate (2304)
    → FusionMLP (2304 → 1024 → 512)
    → 4 Task Heads:
        1. Dark Humor Binary (2 classes)
        2. Target Category  (7 classes) — gated on dark_humor=1
        3. Intensity Level   (3 classes) — gated on dark_humor=1
        4. Risk Score        (continuous [0,1]) — gated on dark_humor=1

Gated Inference:
    During inference, Target/Intensity/Risk heads only activate when
    the model predicts dark_humor=Yes. This ensures we don't assign
    target categories or risk scores to clean content.

Usage:
    model = MultimodalDarkHumorModel(device="cpu")
    outputs = model(batch)
    # outputs = {
    #     "dark_humor_logits": (B, 2),
    #     "target_logits": (B, 7),
    #     "intensity_logits": (B, 3),
    #     "risk_score": (B,),
    #     "fused_features": (B, 512),
    # }
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from multimodal.models.clip_encoder import CLIPEncoder
from multimodal.models.roberta_encoder import RoBERTaEncoder
from multimodal.models.bilstm_encoder import BiLSTMAttentionEncoder


# ─── Fusion MLP ──────────────────────────────────────────────────────────────

class ModalityDropout(nn.Module):
    """
    Drop entire modality branches during training to prevent single-branch dominance.
    
    During training, each branch is independently zeroed out with probability p.
    At most (n_branches - 1) branches can be dropped (at least one always survives).
    During eval, all branches pass through unchanged (like standard dropout).
    
    Reference: "What Makes Training Multi-Modal Classification Networks Hard?"
               (Wang et al., 2020) — modality dropout forces balanced learning.
    """

    def __init__(self, branch_dims: list[int], p: float = 0.15, branch_probs: list[float] | None = None):
        """
        Args:
            branch_dims: List of feature dims for each branch, e.g. [512, 512, 768, 512].
            p: Default drop probability per branch (used when branch_probs is None).
            branch_probs: Per-branch drop probabilities for asymmetric dropout.
                          E.g. [0.12, 0.12, 0.30, 0.10] to drop RoBERTa more aggressively.
        """
        super().__init__()
        self.branch_dims = branch_dims
        self.p = p
        self.branch_probs = branch_probs if branch_probs is not None else [p] * len(branch_dims)
        self.n_branches = len(branch_dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, sum(branch_dims)) — concatenated branch features.
        Returns same shape, with some branches zeroed during training.
        """
        if not self.training or max(self.branch_probs) <= 0:
            return x

        B = x.shape[0]
        # Generate per-branch drop mask (same for all samples in batch)
        keep = torch.ones(self.n_branches, device=x.device)
        for i in range(self.n_branches):
            if torch.rand(1).item() < self.branch_probs[i]:
                keep[i] = 0.0

        # Safety: ensure at least one branch survives
        if keep.sum() == 0:
            keep[torch.randint(self.n_branches, (1,)).item()] = 1.0

        # Scale surviving branches to compensate (like inverted dropout)
        n_kept = keep.sum()
        scale = self.n_branches / n_kept

        # Build per-feature mask from per-branch mask
        feature_mask = []
        for i, dim in enumerate(self.branch_dims):
            feature_mask.append(torch.full((dim,), keep[i].item() * scale, device=x.device))
        feature_mask = torch.cat(feature_mask).unsqueeze(0)  # (1, total_dim)

        return x * feature_mask


class BranchAuxHead(nn.Module):
    """
    Lightweight auxiliary classification head for a single branch.
    Forces each branch to independently learn discriminative features.
    
    branch_dim → 64 → 2  (dark humor binary)
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class FocalCrossEntropyLoss(nn.Module):
    """
    Focal Loss: (1 - p_t)^gamma * CE — focuses on hard examples.
    
    Down-weights easy (already correct) samples and amplifies hard ones.
    Directly improves clean recall by focusing on misclassified clean content.
    Returns per-sample loss (reduction='none') for tier-weight compatibility.
    
    Reference: "Focal Loss for Dense Object Detection" (Lin et al., 2017)
    """

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets, reduction="none",
            label_smoothing=self.label_smoothing,
        )
        p_t = torch.exp(-ce)  # probability of correct class
        return ((1 - p_t) ** self.gamma) * ce


class FusionMLP(nn.Module):
    """
    Multi-modal fusion network.
    Reduces concatenated 2304-dim features to 512-dim fused representation.
    
    2304 → 1024 → 512 with BatchNorm + ReLU + Dropout at each stage.
    """

    def __init__(self, input_dim: int = 2304, hidden_dim: int = 1024,
                 output_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 2304) → (B, 512)"""
        return self.network(x)


# ─── Task Heads ──────────────────────────────────────────────────────────────

class TaskHead(nn.Module):
    """
    A single classification/regression head.
    Linear(in, hidden) → ReLU → Linear(hidden, out)
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


# ─── Full Multimodal Model ──────────────────────────────────────────────────

class MultimodalDarkHumorModel(nn.Module):
    """
    4-Branch Multimodal Dark Humor Detection Model.
    
    Frozen encoders: CLIP (image + text) + DistilRoBERTa
    Trainable: BiLSTM+Attention + FusionMLP + 4 Task Heads
    
    Multi-task with gated inference for target/intensity/risk.
    """

    def __init__(
        self,
        vocab_size: int = 50000,
        bilstm_embedding_dim: int = 256,
        bilstm_hidden: int = 512,
        bilstm_layers: int = 3,
        bilstm_heads: int = 4,
        fusion_hidden: int = 1024,
        fusion_output: int = 512,
        dropout: float = 0.3,
        device: str = "cpu",
        roberta_model_path: str | None = None,
        use_cached_features: bool = False,
        modality_dropout: float = 0.15,
        use_aux_heads: bool = True,
        branch_drop_probs: list[float] | None = None,
    ):
        """
        Args:
            vocab_size: BiLSTM vocabulary size.
            bilstm_*: BiLSTM architecture params.
            fusion_*: Fusion MLP params.
            dropout: Global dropout rate.
            device: Device for frozen encoders.
            roberta_model_path: Path to humor-tuned DistilRoBERTa.
            use_cached_features: If True, skip frozen encoders (features pre-computed).
            modality_dropout: Probability of dropping each modality branch during training.
                              Set to 0 to disable. (default: 0.15)
            use_aux_heads: If True, add per-branch auxiliary classification heads that
                           force each modality to independently learn discriminative
                           features. (default: True)
            branch_drop_probs: Per-branch drop probabilities [clip_img, clip_txt, roberta, bilstm].
                               If None, uses modality_dropout for all. E.g. [0.12, 0.12, 0.30, 0.10].
        """
        super().__init__()
        self.device = device
        self.use_cached_features = use_cached_features
        self.use_aux_heads = use_aux_heads

        # ─── Frozen Encoders (skip if using cached features) ─────────
        if not use_cached_features:
            self.clip_encoder = CLIPEncoder(device=device)
            self.roberta_encoder = RoBERTaEncoder(
                model_path=roberta_model_path, device=device
            )
        else:
            self.clip_encoder = None
            self.roberta_encoder = None

        # ─── Trainable BiLSTM ────────────────────────────────────────
        self.bilstm_encoder = BiLSTMAttentionEncoder(
            vocab_size=vocab_size,
            embedding_dim=bilstm_embedding_dim,
            lstm_hidden=bilstm_hidden,
            lstm_layers=bilstm_layers,
            num_heads=bilstm_heads,
            dropout=dropout,
        )

        # ─── Fusion Network ─────────────────────────────────────────
        # CLIP image (512) + CLIP text (512) + RoBERTa (768) + BiLSTM (512) = 2304
        total_features = 512 + 512 + 768 + 512  # = 2304
        self.fusion = FusionMLP(
            input_dim=total_features,
            hidden_dim=fusion_hidden,
            output_dim=fusion_output,
            dropout=dropout,
        )

        # ─── Task Heads ─────────────────────────────────────────────
        self.dark_humor_head = TaskHead(fusion_output, 128, 2)   # Binary
        self.target_head = TaskHead(fusion_output, 256, 7)       # 7 categories
        self.intensity_head = TaskHead(fusion_output, 128, 4)    # 4 levels (0=none, 1=mild, 2=moderate, 3=high)
        self.risk_head = TaskHead(fusion_output, 128, 1)         # Regression

        # ─── Modality Dropout ────────────────────────────────────────
        # Randomly zeros entire branch embeddings during training to prevent
        # single-branch dominance (e.g., RoBERTa carrying 90%+ of the signal).
        branch_dims = [512, 512, 768, 512]  # CLIP img, CLIP txt, RoBERTa, BiLSTM
        self.modality_dropout = ModalityDropout(branch_dims, p=modality_dropout, branch_probs=branch_drop_probs) if modality_dropout > 0 else None

        # ─── Per-Branch Auxiliary Heads ──────────────────────────────
        # Each branch gets its own lightweight dark-humor classifier.
        # Auxiliary loss forces every branch to learn independently useful features,
        # preventing "lazy" branches from being carried by the dominant one.
        if use_aux_heads:
            self.aux_clip_img = BranchAuxHead(512)
            self.aux_clip_txt = BranchAuxHead(512)
            self.aux_roberta = BranchAuxHead(768)
            self.aux_bilstm = BranchAuxHead(512)
        else:
            self.aux_clip_img = None
            self.aux_clip_txt = None
            self.aux_roberta = None
            self.aux_bilstm = None

    def forward(
        self,
        batch: dict,
        gated: bool = False,
    ) -> dict:
        """
        Forward pass.
        
        Args:
            batch: Dict from DataLoader with keys:
                - "image": (B, 3, 224, 224)
                - "bilstm_ids": (B, T)
                - "bilstm_mask": (B, T)
                - "clip_text": list[str] of length B
                - "roberta_text": list[str] of length B
                
                OR if use_cached_features=True:
                - "clip_image_features": (B, 512)
                - "clip_text_features": (B, 512)
                - "roberta_features": (B, 768)
                - "bilstm_ids": (B, T)
                - "bilstm_mask": (B, T)
                
            gated: If True, zero out target/intensity/risk for dark_humor=0 predictions.
                   Use during inference only.
        
        Returns:
            Dict with logits/scores for each task head.
        """
        # ─── Encode ──────────────────────────────────────────────────
        if self.use_cached_features:
            clip_img_emb = batch["clip_image_features"]     # (B, 512)
            clip_txt_emb = batch["clip_text_features"]      # (B, 512)
            roberta_emb = batch["roberta_features"]         # (B, 768)
        else:
            clip_img_emb = self.clip_encoder.encode_image(batch["image"])
            clip_txt_emb = self.clip_encoder.encode_text(batch["clip_text"])
            roberta_emb = self.roberta_encoder.encode(batch["roberta_text"])

        # BiLSTM (always computed — it's trainable)
        bilstm_emb = self.bilstm_encoder(
            batch["bilstm_ids"], batch["bilstm_mask"]
        )  # (B, 512)

        # Move all to same device
        target_device = bilstm_emb.device
        clip_img_emb = clip_img_emb.to(target_device)
        clip_txt_emb = clip_txt_emb.to(target_device)
        roberta_emb = roberta_emb.to(target_device)

        # ─── Fuse ────────────────────────────────────────────────────
        # Concatenate: (B, 512+512+768+512) = (B, 2304)
        fused_input = torch.cat(
            [clip_img_emb, clip_txt_emb, roberta_emb, bilstm_emb],
            dim=-1,
        )

        # Modality dropout: randomly zero entire branches during training
        if self.modality_dropout is not None:
            fused_input = self.modality_dropout(fused_input)

        fused = self.fusion(fused_input)  # (B, 512)

        # ─── Task Heads ──────────────────────────────────────────────
        dark_humor_logits = self.dark_humor_head(fused)     # (B, 2)
        target_logits = self.target_head(fused)             # (B, 7)
        intensity_logits = self.intensity_head(fused)       # (B, 4)
        risk_score = torch.sigmoid(self.risk_head(fused)).squeeze(-1)  # (B,)

        # ─── Gated Inference ─────────────────────────────────────────
        if gated:
            # Only compute target/intensity/risk for dark_humor predictions
            dark_pred = dark_humor_logits.argmax(dim=-1)  # (B,)
            gate_mask = (dark_pred == 1).float()  # 1 for dark, 0 for clean

            target_logits = target_logits * gate_mask.unsqueeze(-1)
            intensity_logits = intensity_logits * gate_mask.unsqueeze(-1)
            risk_score = risk_score * gate_mask

        result = {
            "dark_humor_logits": dark_humor_logits,
            "target_logits": target_logits,
            "intensity_logits": intensity_logits,
            "risk_score": risk_score,
            "fused_features": fused,
        }

        # ─── Auxiliary per-branch logits (training only) ─────────────
        if self.use_aux_heads and self.aux_clip_img is not None:
            result["aux_clip_img_logits"] = self.aux_clip_img(clip_img_emb.detach() if self.use_cached_features else clip_img_emb)
            result["aux_clip_txt_logits"] = self.aux_clip_txt(clip_txt_emb.detach() if self.use_cached_features else clip_txt_emb)
            result["aux_roberta_logits"] = self.aux_roberta(roberta_emb.detach() if self.use_cached_features else roberta_emb)
            result["aux_bilstm_logits"] = self.aux_bilstm(bilstm_emb)

        return result

    def trainable_parameters(self):
        """Yield only trainable parameters (for optimizer)."""
        # BiLSTM
        yield from self.bilstm_encoder.parameters()
        # Fusion
        yield from self.fusion.parameters()
        # Task heads
        yield from self.dark_humor_head.parameters()
        yield from self.target_head.parameters()
        yield from self.intensity_head.parameters()
        yield from self.risk_head.parameters()
        # Auxiliary per-branch heads
        if self.use_aux_heads and self.aux_clip_img is not None:
            yield from self.aux_clip_img.parameters()
            yield from self.aux_clip_txt.parameters()
            yield from self.aux_roberta.parameters()
            yield from self.aux_bilstm.parameters()

    def param_count(self) -> dict:
        """Detailed parameter count."""
        bilstm_p = self.bilstm_encoder.param_count()
        fusion_p = sum(p.numel() for p in self.fusion.parameters())
        dh_p = sum(p.numel() for p in self.dark_humor_head.parameters())
        tgt_p = sum(p.numel() for p in self.target_head.parameters())
        int_p = sum(p.numel() for p in self.intensity_head.parameters())
        risk_p = sum(p.numel() for p in self.risk_head.parameters())
        heads_total = dh_p + tgt_p + int_p + risk_p

        trainable = sum(p.numel() for p in self.trainable_parameters())

        frozen = 0
        if self.clip_encoder:
            frozen += self.clip_encoder.param_count()["total"]
        if self.roberta_encoder:
            frozen += self.roberta_encoder.param_count()["total"]

        return {
            "bilstm": bilstm_p,
            "fusion_mlp": fusion_p,
            "task_heads": {
                "dark_humor": dh_p,
                "target": tgt_p,
                "intensity": int_p,
                "risk": risk_p,
                "total": heads_total,
            },
            "total_trainable": trainable,
            "total_frozen": frozen,
        }


# ─── Multi-Task Loss ─────────────────────────────────────────────────────────

class MultiTaskLoss(nn.Module):
    """
    Combined loss for all 4 task heads with tier-based weighting.
    
    Loss = w1*CE(dark_humor) + w2*CE(target)*mask + w3*CE(intensity)*mask + w4*MSE(risk)*mask
           + w_aux * mean(CE(aux_branch_i)) for each branch auxiliary head
    
    Where mask = (dark_humor_label == 1) for target/intensity/risk losses
    (we don't penalize predicting target/intensity for clean content).
    
    Auxiliary loss forces each branch to independently predict dark humor,
    preventing single-branch dominance in the fusion layer.
    
    Tier weighting: gold samples contribute more than silver.
    """

    def __init__(
        self,
        task_weights: dict | None = None,
        target_class_weights: torch.Tensor | None = None,
        aux_weight: float = 0.3,
        focal_gamma: float = 0.0,
        label_smoothing: float = 0.0,
    ):
        """
        Args:
            task_weights: Dict of task → loss weight. 
                Default: dark_humor=1.0, target=0.5, intensity=0.3, risk=0.2
            target_class_weights: (7,) tensor for weighted CE on imbalanced targets.
            aux_weight: Weight for combined auxiliary branch losses. (default: 0.3)
            focal_gamma: Gamma for focal loss on dark humor head. 0 = standard CE.
            label_smoothing: Label smoothing epsilon for dark humor CE. (default: 0)
        """
        super().__init__()

        self.task_weights = task_weights or {
            "dark_humor": 1.0,
            "target": 0.5,
            "intensity": 0.3,
            "risk": 0.2,
        }
        self.aux_weight = aux_weight

        # Dark humor: optionally focal loss + label smoothing
        if focal_gamma > 0:
            self.ce_dark = FocalCrossEntropyLoss(gamma=focal_gamma, label_smoothing=label_smoothing)
        else:
            self.ce_dark = nn.CrossEntropyLoss(reduction="none", label_smoothing=label_smoothing)

        self.ce_target = nn.CrossEntropyLoss(
            weight=target_class_weights, reduction="none"
        )
        self.ce_intensity = nn.CrossEntropyLoss(reduction="none")
        self.mse_risk = nn.MSELoss(reduction="none")
        self.ce_aux = nn.CrossEntropyLoss(reduction="mean")  # for aux heads

    def forward(
        self,
        outputs: dict,
        labels: dict,
        tier_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute multi-task loss.
        
        Args:
            outputs: Model outputs dict.
            labels: Dict with keys: dark_humor (B,), target (B,),
                    intensity (B,), risk_score (B,).
            tier_weights: (B,) per-sample tier quality weights.
            
        Returns:
            total_loss: Scalar loss.
            loss_dict: Dict of per-task losses (for logging).
        """
        B = labels["dark_humor"].shape[0]

        # Dark humor loss (always computed)
        loss_dh = self.ce_dark(
            outputs["dark_humor_logits"], labels["dark_humor"]
        )  # (B,)

        # Mask: only compute target/intensity/risk for dark=1 samples
        dark_mask = (labels["dark_humor"] == 1)  # (B,) bool
        n_dark = dark_mask.sum().clamp(min=1)

        # === Masked losses: index into dark-only samples to avoid NaN ===
        # (previous approach used multiplication: CE * mask, but NaN * 0 = NaN)
        if dark_mask.any():
            dark_idx = dark_mask.nonzero(as_tuple=True)[0]

            loss_target = self.ce_target(
                outputs["target_logits"][dark_idx],
                labels["target"][dark_idx],
            )  # (n_dark,)

            loss_intensity = self.ce_intensity(
                outputs["intensity_logits"][dark_idx],
                labels["intensity"][dark_idx],
            )  # (n_dark,)

            loss_risk = self.mse_risk(
                outputs["risk_score"][dark_idx],
                labels["risk_score"][dark_idx],
            )  # (n_dark,)
        else:
            # No dark samples in this batch — zero loss for gated heads
            zero = torch.tensor(0.0, device=loss_dh.device)
            loss_target = zero.unsqueeze(0)
            loss_intensity = zero.unsqueeze(0)
            loss_risk = zero.unsqueeze(0)

        # Apply tier weights if provided
        if tier_weights is not None:
            tw = tier_weights.to(loss_dh.device)
            loss_dh = loss_dh * tw
            if dark_mask.any():
                tw_dark = tw[dark_mask]
                loss_target = loss_target * tw_dark
                loss_intensity = loss_intensity * tw_dark
                loss_risk = loss_risk * tw_dark

        # Average per-task losses
        loss_dh_mean = loss_dh.mean()
        loss_target_mean = loss_target.mean()
        loss_intensity_mean = loss_intensity.mean()
        loss_risk_mean = loss_risk.mean()

        # Weighted combination
        total = (
            self.task_weights["dark_humor"] * loss_dh_mean
            + self.task_weights["target"] * loss_target_mean
            + self.task_weights["intensity"] * loss_intensity_mean
            + self.task_weights["risk"] * loss_risk_mean
        )

        # ─── Auxiliary branch losses ─────────────────────────────────
        # Each branch independently predicts dark humor.
        # This forces every modality to carry discriminative signal.
        aux_loss_total = torch.tensor(0.0, device=loss_dh.device)
        aux_names = ["aux_clip_img_logits", "aux_clip_txt_logits",
                      "aux_roberta_logits", "aux_bilstm_logits"]
        n_aux = 0
        for aux_name in aux_names:
            if aux_name in outputs:
                aux_loss_total = aux_loss_total + self.ce_aux(
                    outputs[aux_name], labels["dark_humor"]
                )
                n_aux += 1

        aux_val = 0.0
        if n_aux > 0:
            aux_loss_mean = aux_loss_total / n_aux
            total = total + self.aux_weight * aux_loss_mean
            aux_val = aux_loss_mean.item()

        loss_dict = {
            "total": total.item(),
            "dark_humor": loss_dh_mean.item(),
            "target": loss_target_mean.item(),
            "intensity": loss_intensity_mean.item(),
            "risk": loss_risk_mean.item(),
            "aux_branches": aux_val,
        }

        return total, loss_dict


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Multimodal Model Test (cached features mode) ===\n")

    device = "cpu"
    B = 4

    # Test in cached mode (no need to load CLIP/RoBERTa)
    model = MultimodalDarkHumorModel(
        vocab_size=50000,
        device=device,
        use_cached_features=True,
    )

    counts = model.param_count()
    print("Parameter counts:")
    print(f"  BiLSTM total:      {counts['bilstm']['total']:>12,}")
    print(f"  Fusion MLP:        {counts['fusion_mlp']:>12,}")
    print(f"  Task heads total:  {counts['task_heads']['total']:>12,}")
    print(f"    dark_humor:      {counts['task_heads']['dark_humor']:>12,}")
    print(f"    target:          {counts['task_heads']['target']:>12,}")
    print(f"    intensity:       {counts['task_heads']['intensity']:>12,}")
    print(f"    risk:            {counts['task_heads']['risk']:>12,}")
    print(f"  Total trainable:   {counts['total_trainable']:>12,}")
    print(f"  Total frozen:      {counts['total_frozen']:>12,}")

    # Dummy batch (cached features)
    batch = {
        "clip_image_features": torch.randn(B, 512),
        "clip_text_features": torch.randn(B, 512),
        "roberta_features": torch.randn(B, 768),
        "bilstm_ids": torch.randint(0, 50000, (B, 128)),
        "bilstm_mask": torch.ones(B, 128, dtype=torch.long),
    }

    outputs = model(batch)
    print(f"\nOutputs:")
    for k, v in outputs.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:>25}: {v.shape}")

    # Test loss
    labels = {
        "dark_humor": torch.tensor([1, 0, 1, 0]),
        "target": torch.tensor([2, 0, 5, 0]),
        "intensity": torch.tensor([1, 0, 2, 0]),
        "risk_score": torch.tensor([0.7, 0.0, 0.9, 0.0]),
    }

    criterion = MultiTaskLoss()
    loss, loss_dict = criterion(outputs, labels)

    print(f"\nLoss breakdown:")
    for k, v in loss_dict.items():
        print(f"  {k:>15}: {v:.4f}")

    # Backward pass
    loss.backward()
    grad_norm = sum(
        p.grad.norm().item() for p in model.trainable_parameters()
        if p.grad is not None
    )
    print(f"\nTotal gradient norm: {grad_norm:.4f}")

    # Test gated inference
    with torch.no_grad():
        gated_outputs = model(batch, gated=True)
        print(f"\nGated inference — risk scores: {gated_outputs['risk_score'].tolist()}")

    print("\nDone.")
