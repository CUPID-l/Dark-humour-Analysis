"""
Phase 3 — Ablation Study
==========================
Trains multiple model variants to measure each branch's contribution.

Variants:
    1. full          — All 4 branches (CLIP-img + CLIP-txt + RoBERTa + BiLSTM)
    2. no_bilstm     — Without BiLSTM (3 branches, 1792-dim fusion input)
    3. no_clip       — Without CLIP image+text (RoBERTa + BiLSTM, 1280-dim)
    4. no_roberta    — Without RoBERTa (CLIP-img + CLIP-txt + BiLSTM, 1536-dim)
    5. bilstm_only   — BiLSTM only (512-dim, no fusion needed)

Usage:
    python -m multimodal.ablation --device cuda --epochs 20 --batch-size 64
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

BASE = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE / "multimodal" / "results"
CHECKPOINT_DIR = BASE / "multimodal" / "checkpoints"


class AblationModel(nn.Module):
    """
    Flexible model that can exclude specific branches for ablation.
    Always uses cached features.
    """

    def __init__(
        self,
        use_clip_image: bool = True,
        use_clip_text: bool = True,
        use_roberta: bool = True,
        use_bilstm: bool = True,
        vocab_size: int = 50000,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.use_clip_image = use_clip_image
        self.use_clip_text = use_clip_text
        self.use_roberta = use_roberta
        self.use_bilstm = use_bilstm

        # Calculate fusion input dim
        fusion_in = 0
        if use_clip_image: fusion_in += 512
        if use_clip_text: fusion_in += 512
        if use_roberta: fusion_in += 768
        if use_bilstm: fusion_in += 512
        self.fusion_in = fusion_in

        branch_names = []
        if use_clip_image: branch_names.append("CLIP-img")
        if use_clip_text: branch_names.append("CLIP-txt")
        if use_roberta: branch_names.append("RoBERTa")
        if use_bilstm: branch_names.append("BiLSTM")
        self.branch_str = "+".join(branch_names)

        # BiLSTM (only if used)
        if use_bilstm:
            from multimodal.models.bilstm_encoder import BiLSTMAttentionEncoder
            self.bilstm = BiLSTMAttentionEncoder(
                vocab_size=vocab_size,
                embedding_dim=256,
                lstm_hidden=512,
                lstm_layers=3,
                num_heads=4,
                dropout=dropout,
            )
        else:
            self.bilstm = None

        # Fusion (adapt to input dim)
        fusion_hidden = min(1024, fusion_in * 2)
        fusion_out = 512

        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, fusion_hidden),
            nn.BatchNorm1d(fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, fusion_out),
            nn.BatchNorm1d(fusion_out),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Task heads
        from multimodal.models.fusion import TaskHead
        self.dh_head = TaskHead(fusion_out, 128, 2)
        self.target_head = TaskHead(fusion_out, 256, 7)
        self.intensity_head = TaskHead(fusion_out, 128, 4)
        self.risk_head = TaskHead(fusion_out, 128, 1)

    def forward(self, batch, gated=False):
        parts = []
        if self.use_clip_image:
            parts.append(batch["clip_image_features"])
        if self.use_clip_text:
            parts.append(batch["clip_text_features"])
        if self.use_roberta:
            parts.append(batch["roberta_features"])
        if self.use_bilstm:
            bilstm_out = self.bilstm(batch["bilstm_ids"], batch["bilstm_mask"])
            parts.append(bilstm_out)

        fused_input = torch.cat(parts, dim=-1)
        fused = self.fusion(fused_input)

        dh_logits = self.dh_head(fused)
        target_logits = self.target_head(fused)
        intensity_logits = self.intensity_head(fused)
        risk_score = torch.sigmoid(self.risk_head(fused)).squeeze(-1)

        if gated:
            dh_pred = dh_logits.argmax(dim=-1)
            non_dark = (dh_pred == 0)
            target_logits[non_dark] = 0
            intensity_logits[non_dark] = 0
            risk_score = risk_score.clone()
            risk_score[non_dark] = 0

        return {
            "dark_humor_logits": dh_logits,
            "target_logits": target_logits,
            "intensity_logits": intensity_logits,
            "risk_score": risk_score,
            "fused_features": fused,
        }

    def trainable_parameters(self):
        return self.parameters()  # all params are trainable in ablation models

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


# ─── Ablation Variants ───────────────────────────────────────────────────────

ABLATION_CONFIGS = {
    "full": {
        "use_clip_image": True, "use_clip_text": True,
        "use_roberta": True, "use_bilstm": True,
    },
    "no_bilstm": {
        "use_clip_image": True, "use_clip_text": True,
        "use_roberta": True, "use_bilstm": False,
    },
    "no_clip": {
        "use_clip_image": False, "use_clip_text": False,
        "use_roberta": True, "use_bilstm": True,
    },
    "no_roberta": {
        "use_clip_image": True, "use_clip_text": True,
        "use_roberta": False, "use_bilstm": True,
    },
    "bilstm_only": {
        "use_clip_image": False, "use_clip_text": False,
        "use_roberta": False, "use_bilstm": True,
    },
}


def train_ablation_variant(name, config, args):
    """Train one ablation variant and return results."""
    device = torch.device(args.device)

    print(f"\n{'='*70}")
    print(f"  ABLATION: {name}")
    print(f"  Config: {config}")
    print(f"{'='*70}")

    # Model
    model = AblationModel(dropout=args.dropout, **config).to(device)
    n_params = model.param_count()
    print(f"  Branches: {model.branch_str}")
    print(f"  Fusion input dim: {model.fusion_in}")
    print(f"  Total params: {n_params / 1e6:.2f}M")

    # Data
    from multimodal.cached_dataset import create_cached_dataloaders
    loaders = create_cached_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Loss
    from multimodal.models.fusion import MultiTaskLoss
    criterion = MultiTaskLoss().to(device)

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=args.lr * 0.01)

    # Train
    from multimodal.train_multimodal import train_one_epoch, evaluate

    best_val_f1 = 0
    best_epoch = 0
    patience_counter = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, epoch,
        )
        val_metrics = evaluate(model, loaders["val"], criterion, device)
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["total"],
            "val_loss": val_metrics["total"],
            "val_dh_f1": val_metrics["dh_f1"],
            "val_dh_acc": val_metrics["dh_accuracy"],
            "val_target_acc": val_metrics["target_accuracy"],
        })

        print(f"  Epoch {epoch}/{args.epochs} | "
              f"train_loss={train_metrics['total']:.4f} | "
              f"val_loss={val_metrics['total']:.4f} | "
              f"val_f1={val_metrics['dh_f1']:.1f}% | "
              f"val_target={val_metrics['target_accuracy']:.1f}%")

        if val_metrics["dh_f1"] > best_val_f1:
            best_val_f1 = val_metrics["dh_f1"]
            best_epoch = epoch
            patience_counter = 0
            # Save best
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "config": config,
            }, CHECKPOINT_DIR / f"ablation_{name}_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Test with best model
    best_ckpt = torch.load(CHECKPOINT_DIR / f"ablation_{name}_best.pt",
                           map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics = evaluate(model, loaders["test"], criterion, device)

    result = {
        "name": name,
        "branches": model.branch_str,
        "fusion_input_dim": model.fusion_in,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "test_metrics": test_metrics,
        "history": history,
        "config": config,
    }

    print(f"\n  {name} RESULTS:")
    print(f"    Best epoch:      {best_epoch}")
    print(f"    Val F1:          {best_val_f1:.2f}%")
    print(f"    Test DH Acc:     {test_metrics['dh_accuracy']:.2f}%")
    print(f"    Test DH F1:      {test_metrics['dh_f1']:.2f}%")
    print(f"    Test Target Acc: {test_metrics['target_accuracy']:.2f}%")

    return result


def run_ablation(args):
    """Run all ablation variants."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Select which variants to run
    if args.variants:
        variants = {k: ABLATION_CONFIGS[k] for k in args.variants}
    else:
        variants = ABLATION_CONFIGS

    results = {}
    for name, config in variants.items():
        results[name] = train_ablation_variant(name, config, args)

    # ── Summary Table ────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("  ABLATION STUDY RESULTS")
    print("=" * 90)
    print(f"  {'Variant':<15} {'Branches':<30} {'Params':>8} {'ValF1':>7} "
          f"{'TestAcc':>8} {'TestF1':>7} {'TargAcc':>8}")
    print(f"  {'─'*86}")

    for name, r in results.items():
        tm = r["test_metrics"]
        print(f"  {name:<15} {r['branches']:<30} "
              f"{r['n_params']/1e6:>7.1f}M "
              f"{r['best_val_f1']:>6.1f}% "
              f"{tm['dh_accuracy']:>7.1f}% "
              f"{tm['dh_f1']:>6.1f}% "
              f"{tm['target_accuracy']:>7.1f}%")

    # BiLSTM contribution
    if "full" in results and "no_bilstm" in results:
        delta_f1 = results["full"]["test_metrics"]["dh_f1"] - results["no_bilstm"]["test_metrics"]["dh_f1"]
        delta_target = results["full"]["test_metrics"]["target_accuracy"] - results["no_bilstm"]["test_metrics"]["target_accuracy"]
        print(f"\n  BiLSTM contribution: F1 {delta_f1:+.2f}%, Target Acc {delta_target:+.2f}%")

    # Save
    out_path = RESULTS_DIR / "ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Full results saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Ablation study")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--variants", nargs="+", choices=list(ABLATION_CONFIGS.keys()),
                        help="Run specific variants (default: all)")
    args = parser.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
