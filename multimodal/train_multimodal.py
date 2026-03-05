"""
Phase 3 — Multimodal Training Script
======================================
Trains only the BiLSTM+Attention + FusionMLP + Task Heads (~36.5M params)
using pre-cached frozen encoder features from CLIP + RoBERTa.

Usage (Colab T4):
    python -m multimodal.train_multimodal --device cuda --epochs 30 --batch-size 64
    
Usage (local CPU — slow, for testing):
    python -m multimodal.train_multimodal --device cpu --epochs 2 --batch-size 16
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR

BASE = Path(__file__).resolve().parent.parent  # final_project/
RESULTS_DIR = BASE / "multimodal" / "results"
CHECKPOINT_DIR = BASE / "multimodal" / "checkpoints"


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, grad_clip=1.0, trainable_params=None, mixup_alpha=0.0):
    """Train for one epoch. Returns average loss dict."""
    model.train()
    total_losses = {"total": 0, "dark_humor": 0, "target": 0, "intensity": 0, "risk": 0, "aux_branches": 0}
    n_batches = 0
    correct_dh = 0
    total_dh = 0

    t0 = time.time()
    for i, batch in enumerate(loader):
        # Move to device
        batch_gpu = {
            "clip_image_features": batch["clip_image_features"].to(device),
            "clip_text_features": batch["clip_text_features"].to(device),
            "roberta_features": batch["roberta_features"].to(device),
            "bilstm_ids": batch["bilstm_ids"].to(device),
            "bilstm_mask": batch["bilstm_mask"].to(device),
        }
        labels = {
            "dark_humor": batch["dark_humor"].to(device),
            "target": batch["target"].to(device),
            "intensity": batch["intensity"].to(device),
            "risk_score": batch["risk_score"].to(device),
        }
        tier_weights = batch["tier_weight"].to(device)

        # Forward (with optional feature-space mixup)
        if mixup_alpha > 0:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            B_size = batch_gpu["clip_image_features"].size(0)
            idx = torch.randperm(B_size, device=device)

            # Mix only cached features (BiLSTM uses discrete tokens — no mixing)
            for fkey in ("clip_image_features", "clip_text_features", "roberta_features"):
                batch_gpu[fkey] = lam * batch_gpu[fkey] + (1 - lam) * batch_gpu[fkey][idx]

            outputs = model(batch_gpu)
            labels_b = {k: v[idx] for k, v in labels.items()}
            tw_b = tier_weights[idx]
            loss_a, ld_a = criterion(outputs, labels, tier_weights=tier_weights)
            loss_b, ld_b = criterion(outputs, labels_b, tier_weights=tw_b)
            loss = lam * loss_a + (1 - lam) * loss_b
            loss_dict = {k: lam * ld_a[k] + (1 - lam) * ld_b[k] for k in ld_a}
        else:
            outputs = model(batch_gpu)
            loss, loss_dict = criterion(outputs, labels, tier_weights=tier_weights)

        # Backward
        optimizer.zero_grad()
        
        # NaN guard — skip corrupt batches instead of poisoning the model
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  [!] NaN/Inf loss at batch {i+1} — skipping")
            continue
        
        loss.backward()

        # Gradient clipping
        if grad_clip > 0:
            params = trainable_params if trainable_params is not None else list(model.trainable_parameters())
            torch.nn.utils.clip_grad_norm_(params, grad_clip)

        optimizer.step()

        # Track metrics
        for k in total_losses:
            total_losses[k] += loss_dict[k]
        n_batches += 1

        # Dark humor accuracy
        preds = outputs["dark_humor_logits"].argmax(dim=-1)
        correct_dh += (preds == labels["dark_humor"]).sum().item()
        total_dh += labels["dark_humor"].shape[0]

        # Progress (every 50 batches)
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            avg_loss = total_losses["total"] / n_batches
            acc = correct_dh / total_dh * 100
            print(f"  [{i+1}/{len(loader)}] loss={avg_loss:.4f} dh_acc={acc:.1f}% "
                  f"({elapsed:.0f}s)", flush=True)

    # Average
    avg_losses = {k: v / n_batches for k, v in total_losses.items()}
    avg_losses["dh_accuracy"] = correct_dh / total_dh * 100
    avg_losses["epoch_time"] = time.time() - t0

    return avg_losses


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate on val/test set. Returns loss dict + metrics."""
    model.eval()
    total_losses = {"total": 0, "dark_humor": 0, "target": 0, "intensity": 0, "risk": 0, "aux_branches": 0}
    n_batches = 0

    all_dh_preds = []
    all_dh_labels = []
    all_target_preds = []
    all_target_labels = []
    all_intensity_preds = []
    all_intensity_labels = []
    all_risk_preds = []
    all_risk_labels = []
    all_dark_mask = []

    for batch in loader:
        batch_gpu = {
            "clip_image_features": batch["clip_image_features"].to(device),
            "clip_text_features": batch["clip_text_features"].to(device),
            "roberta_features": batch["roberta_features"].to(device),
            "bilstm_ids": batch["bilstm_ids"].to(device),
            "bilstm_mask": batch["bilstm_mask"].to(device),
        }
        labels = {
            "dark_humor": batch["dark_humor"].to(device),
            "target": batch["target"].to(device),
            "intensity": batch["intensity"].to(device),
            "risk_score": batch["risk_score"].to(device),
        }
        tier_weights = batch["tier_weight"].to(device)

        outputs = model(batch_gpu)
        _, loss_dict = criterion(outputs, labels, tier_weights=tier_weights)

        for k in total_losses:
            total_losses[k] += loss_dict[k]
        n_batches += 1

        # Collect predictions
        dh_pred = outputs["dark_humor_logits"].argmax(dim=-1)
        all_dh_preds.append(dh_pred.cpu())
        all_dh_labels.append(labels["dark_humor"].cpu())

        dark_mask = (labels["dark_humor"] == 1).cpu()
        all_dark_mask.append(dark_mask)

        all_target_preds.append(outputs["target_logits"].argmax(dim=-1).cpu())
        all_target_labels.append(labels["target"].cpu())
        all_intensity_preds.append(outputs["intensity_logits"].argmax(dim=-1).cpu())
        all_intensity_labels.append(labels["intensity"].cpu())
        all_risk_preds.append(outputs["risk_score"].cpu())
        all_risk_labels.append(labels["risk_score"].cpu())

    # Average losses
    avg_losses = {k: v / n_batches for k, v in total_losses.items()}

    # Concatenate all predictions
    dh_preds = torch.cat(all_dh_preds)
    dh_labels = torch.cat(all_dh_labels)
    dark_mask = torch.cat(all_dark_mask)
    target_preds = torch.cat(all_target_preds)
    target_labels = torch.cat(all_target_labels)
    intensity_preds = torch.cat(all_intensity_preds)
    intensity_labels = torch.cat(all_intensity_labels)
    risk_preds = torch.cat(all_risk_preds)
    risk_labels = torch.cat(all_risk_labels)

    # ── Metrics ──────────────────────────────────────────────────────
    # Dark humor accuracy
    dh_acc = (dh_preds == dh_labels).float().mean().item() * 100

    # Per-class accuracy for dark humor
    dh_dark_acc = (dh_preds[dh_labels == 1] == 1).float().mean().item() * 100 if (dh_labels == 1).any() else 0
    dh_clean_acc = (dh_preds[dh_labels == 0] == 0).float().mean().item() * 100 if (dh_labels == 0).any() else 0

    # F1 for dark humor (binary)
    tp = ((dh_preds == 1) & (dh_labels == 1)).sum().float()
    fp = ((dh_preds == 1) & (dh_labels == 0)).sum().float()
    fn = ((dh_preds == 0) & (dh_labels == 1)).sum().float()
    precision = (tp / (tp + fp + 1e-8)).item()
    recall = (tp / (tp + fn + 1e-8)).item()
    f1 = (2 * precision * recall / (precision + recall + 1e-8))

    # Target accuracy (dark humor samples only)
    if dark_mask.any():
        target_acc = (target_preds[dark_mask] == target_labels[dark_mask]).float().mean().item() * 100
        intensity_acc = (intensity_preds[dark_mask] == intensity_labels[dark_mask]).float().mean().item() * 100
        risk_mae = (risk_preds[dark_mask] - risk_labels[dark_mask]).abs().mean().item()
    else:
        target_acc = 0
        intensity_acc = 0
        risk_mae = 0

    metrics = {
        "dh_accuracy": dh_acc,
        "dh_dark_recall": dh_dark_acc,
        "dh_clean_recall": dh_clean_acc,
        "dh_precision": precision * 100,
        "dh_recall": recall * 100,
        "dh_f1": f1 * 100,
        "target_accuracy": target_acc,
        "intensity_accuracy": intensity_acc,
        "risk_mae": risk_mae,
    }

    avg_losses.update(metrics)
    return avg_losses


@torch.no_grad()
def threshold_sweep(model, loader, device, thresholds=None):
    """Sweep DH classification thresholds. Returns (best_thresh, best_f1, all_results)."""
    if thresholds is None:
        thresholds = np.arange(0.30, 0.71, 0.02)

    model.eval()
    all_probs, all_labels = [], []

    for batch in loader:
        batch_gpu = {
            "clip_image_features": batch["clip_image_features"].to(device),
            "clip_text_features": batch["clip_text_features"].to(device),
            "roberta_features": batch["roberta_features"].to(device),
            "bilstm_ids": batch["bilstm_ids"].to(device),
            "bilstm_mask": batch["bilstm_mask"].to(device),
        }
        outputs = model(batch_gpu)
        probs = torch.softmax(outputs["dark_humor_logits"], dim=-1)[:, 1]
        all_probs.append(probs.cpu())
        all_labels.append(batch["dark_humor"])

    probs = torch.cat(all_probs)
    labels = torch.cat(all_labels)

    best_f1, best_thresh = 0.0, 0.5
    results = []

    for thresh in thresholds:
        preds = (probs >= thresh).long()
        tp = ((preds == 1) & (labels == 1)).sum().float()
        fp = ((preds == 1) & (labels == 0)).sum().float()
        fn = ((preds == 0) & (labels == 1)).sum().float()
        tn = ((preds == 0) & (labels == 0)).sum().float()

        prec = (tp / (tp + fp + 1e-8)).item()
        rec = (tp / (tp + fn + 1e-8)).item()
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        cr = (tn / (tn + fp + 1e-8)).item()

        results.append({
            "threshold": round(float(thresh), 2),
            "f1": round(f1 * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "clean_recall": round(cr * 100, 2),
        })
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)

    return best_thresh, best_f1 * 100, results


@torch.no_grad()
def evaluate_with_threshold(model, loader, device, threshold=0.5):
    """Evaluate using a specific DH threshold instead of argmax (0.5)."""
    model.eval()
    all_probs, all_labels = [], []
    all_target_preds, all_target_labels = [], []
    all_intensity_preds, all_intensity_labels = [], []
    all_risk_preds, all_risk_labels = [], []

    for batch in loader:
        batch_gpu = {
            "clip_image_features": batch["clip_image_features"].to(device),
            "clip_text_features": batch["clip_text_features"].to(device),
            "roberta_features": batch["roberta_features"].to(device),
            "bilstm_ids": batch["bilstm_ids"].to(device),
            "bilstm_mask": batch["bilstm_mask"].to(device),
        }
        outputs = model(batch_gpu)
        probs = torch.softmax(outputs["dark_humor_logits"], dim=-1)[:, 1]
        all_probs.append(probs.cpu())
        all_labels.append(batch["dark_humor"])
        all_target_preds.append(outputs["target_logits"].argmax(dim=-1).cpu())
        all_target_labels.append(batch["target"])
        all_intensity_preds.append(outputs["intensity_logits"].argmax(dim=-1).cpu())
        all_intensity_labels.append(batch["intensity"])
        all_risk_preds.append(outputs["risk_score"].cpu())
        all_risk_labels.append(batch["risk_score"])

    probs = torch.cat(all_probs)
    labels = torch.cat(all_labels)
    dh_preds = (probs >= threshold).long()
    dark_mask = (labels == 1)

    dh_acc = (dh_preds == labels).float().mean().item() * 100
    tp = ((dh_preds == 1) & (labels == 1)).sum().float()
    fp = ((dh_preds == 1) & (labels == 0)).sum().float()
    fn = ((dh_preds == 0) & (labels == 1)).sum().float()
    tn = ((dh_preds == 0) & (labels == 0)).sum().float()
    precision = (tp / (tp + fp + 1e-8)).item()
    recall = (tp / (tp + fn + 1e-8)).item()
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    clean_recall = (tn / (tn + fp + 1e-8)).item()

    target_preds = torch.cat(all_target_preds)
    target_labels = torch.cat(all_target_labels)
    intensity_preds = torch.cat(all_intensity_preds)
    intensity_labels = torch.cat(all_intensity_labels)
    risk_preds = torch.cat(all_risk_preds)
    risk_labels = torch.cat(all_risk_labels)

    target_acc = (target_preds[dark_mask] == target_labels[dark_mask]).float().mean().item() * 100 if dark_mask.any() else 0
    intensity_acc = (intensity_preds[dark_mask] == intensity_labels[dark_mask]).float().mean().item() * 100 if dark_mask.any() else 0
    risk_mae = (risk_preds[dark_mask] - risk_labels[dark_mask]).abs().mean().item() if dark_mask.any() else 0

    return {
        "dh_accuracy": dh_acc,
        "dh_dark_recall": recall * 100,
        "dh_clean_recall": clean_recall * 100,
        "dh_precision": precision * 100,
        "dh_recall": recall * 100,
        "dh_f1": f1 * 100,
        "target_accuracy": target_acc,
        "intensity_accuracy": intensity_acc,
        "risk_mae": risk_mae,
        "threshold": threshold,
    }


def train(args):
    """Main training loop."""
    device = torch.device(args.device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  MULTIMODAL DARK HUMOR DETECTION — TRAINING")
    print("=" * 70)
    print(f"  Device:     {device}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  LR:         {args.lr}")
    print(f"  Grad clip:  {args.grad_clip}")
    print(f"  Patience:   {args.patience}")
    print(f"  Warmup:     {args.warmup_epochs} epochs")
    print(f"  Focal \u03b3:    {args.focal_gamma}")
    print(f"  Label smooth: {args.label_smoothing}")
    if args.branch_drop_probs:
        print(f"  Branch drops: {args.branch_drop_probs}")
    if args.resume_from:
        print(f"  Resume from:  {args.resume_from}")
    if args.mixup_alpha > 0:
        print(f"  Mixup alpha:  {args.mixup_alpha}")
    if args.swa:
        print(f"  SWA:          start={args.swa_start}")
    print("=" * 70)

    # ── Data ─────────────────────────────────────────────────────────
    print("\n[1/4] Loading cached feature datasets...")
    from multimodal.cached_dataset import create_cached_dataloaders
    loaders = create_cached_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_length=128,
    )
    print(f"  Train batches: {len(loaders['train'])}")
    print(f"  Val batches:   {len(loaders['val'])}")

    # ── Model ────────────────────────────────────────────────────────
    print("\n[2/4] Building model (cached features mode)...")
    from multimodal.models.fusion import MultimodalDarkHumorModel, MultiTaskLoss

    model = MultimodalDarkHumorModel(
        vocab_size=50000,
        bilstm_embedding_dim=256,
        bilstm_hidden=512,
        bilstm_layers=3,
        bilstm_heads=4,
        fusion_hidden=1024,
        fusion_output=512,
        dropout=args.dropout,
        device=str(device),
        use_cached_features=True,
        modality_dropout=args.modality_dropout,
        use_aux_heads=args.use_aux_heads,
        branch_drop_probs=args.branch_drop_probs,
    ).to(device)

    raw_model = model  # unwrapped reference for checkpoint save/load
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"  Using {torch.cuda.device_count()} GPUs (DataParallel)")
        model = nn.DataParallel(model)

    counts = raw_model.param_count()
    print(f"  Trainable params:  {counts['total_trainable'] / 1e6:.2f}M")
    print(f"  BiLSTM:            {counts['bilstm']['total'] / 1e6:.2f}M")
    print(f"  Fusion MLP:        {counts['fusion_mlp'] / 1e6:.2f}M")
    print(f"  Task heads:        {counts['task_heads']['total'] / 1e6:.2f}M")

    # ── Resume from checkpoint (warm start) ──────────────────────
    if args.resume_from:
        resume_path = Path(args.resume_from)
        if resume_path.exists():
            print(f"\n  Loading warm-start checkpoint: {resume_path.name}")
            ckpt = torch.load(resume_path, map_location=device, weights_only=True)
            raw_model.load_state_dict(ckpt["model_state_dict"], strict=False)
            resumed_epoch = ckpt.get("epoch", "?")
            old_f1 = ckpt.get("val_metrics", {}).get("dh_f1", 0)
            print(f"  ✓ Warm start from epoch {resumed_epoch} (val F1={old_f1:.1f}%)")
        else:
            print(f"  ⚠ Resume checkpoint not found: {resume_path}. Training from scratch.")

    # ── Loss ─────────────────────────────────────────────────────────
    # Compute class weights for imbalanced target categories
    import pandas as pd
    train_df = pd.read_csv(BASE / "data" / "final" / "final_train.csv")
    dark_mask_train = train_df["dark_humor"] == 1
    target_counts = train_df.loc[dark_mask_train, "target"].value_counts().sort_index()
    n_target_classes = 7
    target_weights = torch.zeros(n_target_classes)
    total_dark = dark_mask_train.sum()
    for cls_id in range(n_target_classes):
        count = target_counts.get(cls_id, 1)
        target_weights[cls_id] = total_dark / (n_target_classes * max(count, 1))
    # Clamp extreme weights — classes with <1% samples would get 100x weight,
    # causing gradient explosion and NaN loss
    target_weights = target_weights.clamp(max=10.0)
    target_weights = target_weights.to(device)
    print(f"\n  Target class weights (clamped to max 10): {target_weights.tolist()}")

    criterion = MultiTaskLoss(
        task_weights={
            "dark_humor": args.w_dh,
            "target": args.w_target,
            "intensity": args.w_intensity,
            "risk": args.w_risk,
        },
        target_class_weights=target_weights,
        aux_weight=args.aux_weight,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
    ).to(device)

    # ── Optimizer + Scheduler ────────────────────────────────────────
    print("\n[3/4] Setting up optimizer...")
    trainable_params = list(raw_model.trainable_parameters())
    optimizer = AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )

    # Warmup + cosine annealing
    if args.warmup_epochs > 0:
        warmup_sched = LinearLR(optimizer, start_factor=0.01, total_iters=args.warmup_epochs)
        main_sched = CosineAnnealingWarmRestarts(
            optimizer, T_0=args.T_0, T_mult=2, eta_min=args.lr * 0.01,
        )
        scheduler = SequentialLR(
            optimizer, [warmup_sched, main_sched], milestones=[args.warmup_epochs],
        )
    else:
        scheduler = CosineAnnealingWarmRestarts(
            optimizer, T_0=args.T_0, T_mult=2, eta_min=args.lr * 0.01,
        )

    # ── Training Loop ────────────────────────────────────────────────
    print(f"\n[4/4] Training for {args.epochs} epochs...")
    if args.mixup_alpha > 0:
        print(f"  Feature-space mixup: alpha={args.mixup_alpha}")
    if args.swa:
        print(f"  SWA: averaging from epoch {args.swa_start}")
    print("-" * 70)

    history = {"train": [], "val": []}
    best_val_f1 = 0
    best_epoch = 0
    patience_counter = 0

    # SWA running average state
    swa_state = {}
    swa_n = 0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs} (lr={optimizer.param_groups[0]['lr']:.6f})")

        # Train
        train_metrics = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, epoch,
            grad_clip=args.grad_clip, trainable_params=trainable_params,
            mixup_alpha=args.mixup_alpha,
        )
        print(f"  TRAIN | loss={train_metrics['total']:.4f} "
              f"dh_acc={train_metrics['dh_accuracy']:.1f}% "
              f"time={train_metrics['epoch_time']:.0f}s")

        # Validate
        val_metrics = evaluate(model, loaders["val"], criterion, device)
        print(f"  VAL   | loss={val_metrics['total']:.4f} "
              f"dh_acc={val_metrics['dh_accuracy']:.1f}% "
              f"dh_f1={val_metrics['dh_f1']:.1f}% "
              f"clean_recall={val_metrics['dh_clean_recall']:.1f}% "
              f"target_acc={val_metrics['target_accuracy']:.1f}%")

        # Step scheduler (skip during SWA phase — SWA uses constant LR)
        if not (args.swa and epoch >= args.swa_start):
            scheduler.step()

        # ── SWA: accumulate running average ──────────────────────
        if args.swa and epoch >= args.swa_start:
            swa_n += 1
            for k, v in raw_model.state_dict().items():
                if any(k.startswith(p) for p in ["bilstm", "fusion", "dark_humor", "target", "intensity", "risk"]):
                    if k not in swa_state:
                        swa_state[k] = v.cpu().float().clone()
                    else:
                        swa_state[k] = (swa_state[k] * (swa_n - 1) + v.cpu().float()) / swa_n
            if swa_n == 1:
                print(f"  [SWA] Started accumulating (epoch {epoch})")
            elif swa_n % 5 == 0:
                print(f"  [SWA] {swa_n} checkpoints averaged")

        # Record history
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        # ── Early Stopping ───────────────────────────────────────────
        val_f1 = val_metrics["dh_f1"]
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0

            # Save best model
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": {
                    k: v.cpu() for k, v in raw_model.state_dict().items()
                    if any(k.startswith(p) for p in ["bilstm", "fusion", "dark_humor", "target", "intensity", "risk"])
                },
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "args": vars(args),
            }
            best_path = CHECKPOINT_DIR / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"  ★ New best! F1={val_f1:.1f}% → saved to {best_path.name}")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{args.patience})")

            if patience_counter >= args.patience:
                print(f"\n  Early stopping at epoch {epoch}!")
                break

        # Save periodic checkpoint
        if epoch % args.save_every == 0:
            ckpt_path = CHECKPOINT_DIR / f"checkpoint_epoch{epoch}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }, ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path.name}")
    # ── SWA: apply averaged weights ──────────────────────────────
    if args.swa and swa_n > 0:
        print(f"\n  Applying SWA (averaged {swa_n} checkpoints from epoch {args.swa_start})...")
        raw_model.load_state_dict(swa_state, strict=False)

        # Update BatchNorm statistics with averaged weights
        print("  Updating BatchNorm statistics...")
        model.train()
        with torch.no_grad():
            for batch in loaders["train"]:
                batch_gpu = {
                    "clip_image_features": batch["clip_image_features"].to(device),
                    "clip_text_features": batch["clip_text_features"].to(device),
                    "roberta_features": batch["roberta_features"].to(device),
                    "bilstm_ids": batch["bilstm_ids"].to(device),
                    "bilstm_mask": batch["bilstm_mask"].to(device),
                }
                model(batch_gpu)
        model.eval()

        swa_metrics = evaluate(model, loaders["val"], criterion, device)
        swa_f1 = swa_metrics["dh_f1"]
        print(f"  SWA val F1: {swa_f1:.2f}% (vs best single epoch: {best_val_f1:.2f}%)")

        if swa_f1 >= best_val_f1:
            print(f"  ★ SWA improved! Saving as best model.")
            best_val_f1 = swa_f1
            best_epoch = f"SWA({args.swa_start}-{epoch})"
            checkpoint = {
                "epoch": f"SWA-{swa_n}",
                "model_state_dict": {
                    k: v.cpu() for k, v in raw_model.state_dict().items()
                    if any(k.startswith(p) for p in ["bilstm", "fusion", "dark_humor", "target", "intensity", "risk"])
                },
                "val_metrics": swa_metrics,
                "args": vars(args),
            }
            torch.save(checkpoint, CHECKPOINT_DIR / "best_model.pt")
        else:
            print("  SWA did not improve. Keeping original best checkpoint.")
    # ── Final Report ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  TRAINING COMPLETE")
    print("=" * 70)
    print(f"  Best epoch:     {best_epoch}")
    print(f"  Best val F1:    {best_val_f1:.2f}%")

    # Evaluate on test set with best model
    best_path = CHECKPOINT_DIR / "best_model.pt"
    if best_path.exists():
        print("\n  Loading best model for test evaluation...")
        best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
        raw_model.load_state_dict(best_ckpt["model_state_dict"], strict=False)
    else:
        print("\n  WARNING: No best checkpoint saved (val F1 never improved).")
        print("  Evaluating with last epoch's model state instead.")

    test_metrics = evaluate(model, loaders["test"], criterion, device)
    print(f"\n  TEST RESULTS:")
    print(f"    Dark Humor Accuracy:  {test_metrics['dh_accuracy']:.2f}%")
    print(f"    Dark Humor F1:        {test_metrics['dh_f1']:.2f}%")
    print(f"    Dark Humor Precision: {test_metrics['dh_precision']:.2f}%")
    print(f"    Dark Humor Recall:    {test_metrics['dh_recall']:.2f}%")
    print(f"    Target Accuracy:      {test_metrics['target_accuracy']:.2f}%")
    print(f"    Intensity Accuracy:   {test_metrics['intensity_accuracy']:.2f}%")
    print(f"    Risk MAE:             {test_metrics['risk_mae']:.4f}")

    # ── Threshold Sweep ──────────────────────────────────────────────────
    optimal_threshold = 0.5
    threshold_results = None
    test_optimized = None

    if args.threshold_sweep:
        print("\n  Running threshold sweep on val set...")
        opt_thresh, opt_f1, sweep_data = threshold_sweep(
            model, loaders["val"], device
        )
        optimal_threshold = opt_thresh
        threshold_results = sweep_data
        print(f"  Optimal threshold: {opt_thresh:.2f} → val F1: {opt_f1:.1f}%")

        # Print sweep table
        print(f"\n  {'Threshold':>10} {'F1':>7} {'Prec':>7} {'Recall':>7} {'CleanRec':>9}")
        print(f"  {'─'*42}")
        for r in sweep_data:
            marker = " ★" if abs(r["threshold"] - opt_thresh) < 0.005 else ""
            print(f"  {r['threshold']:>10.2f} {r['f1']:>6.1f}% {r['precision']:>6.1f}% "
                  f"{r['recall']:>6.1f}% {r['clean_recall']:>8.1f}%{marker}")

        # Re-evaluate test set with optimal threshold
        print(f"\n  Re-evaluating test set with threshold={opt_thresh:.2f}...")
        test_optimized = evaluate_with_threshold(
            model, loaders["test"], device, threshold=opt_thresh
        )
        print(f"\n  ┌─────────────────────────────────────────────────┐")
        print(f"  │  Test @ 0.50: F1={test_metrics['dh_f1']:.2f}%  "
              f"Clean={test_metrics['dh_clean_recall']:.1f}%  │")
        print(f"  │  Test @ {opt_thresh:.2f}: F1={test_optimized['dh_f1']:.2f}%  "
              f"Clean={test_optimized['dh_clean_recall']:.1f}%  │")
        delta = test_optimized['dh_f1'] - test_metrics['dh_f1']
        print(f"  │  Improvement: {'+'if delta>0 else ''}{delta:.2f}% F1"
              f"{'':>24}│")
        print(f"  └─────────────────────────────────────────────────┘")

    # Save history + test results
    results = {
        "history": history,
        "test_metrics": test_metrics,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "args": vars(args),
    }
    if threshold_results:
        results["threshold_sweep"] = threshold_results
        results["optimal_threshold"] = optimal_threshold
    if test_optimized:
        results["test_metrics_optimized"] = test_optimized

    results_path = RESULTS_DIR / "training_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")

    return results


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train multimodal dark humor detector")

    # Training
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--save-every", type=int, default=5, help="Save checkpoint every N epochs")
    parser.add_argument("--num-workers", type=int, default=2)

    # Scheduler
    parser.add_argument("--T_0", type=int, default=5, help="CosineAnnealing restart period")

    # Loss weights
    parser.add_argument("--w-dh", type=float, default=1.0, help="Dark humor loss weight")
    parser.add_argument("--w-target", type=float, default=0.5, help="Target loss weight")
    parser.add_argument("--w-intensity", type=float, default=0.3, help="Intensity loss weight")
    parser.add_argument("--w-risk", type=float, default=0.2, help="Risk loss weight")

    # Multimodal balancing
    parser.add_argument("--modality-dropout", type=float, default=0.15,
                        help="Probability of dropping each modality branch during training (0 to disable)")
    parser.add_argument("--use-aux-heads", action="store_true", default=True,
                        help="Add per-branch auxiliary classification heads")
    parser.add_argument("--no-aux-heads", action="store_false", dest="use_aux_heads",
                        help="Disable per-branch auxiliary heads")
    parser.add_argument("--aux-weight", type=float, default=0.3,
                        help="Weight for auxiliary branch losses")
    parser.add_argument("--warmup-epochs", type=int, default=2,
                        help="Linear LR warmup epochs (0 to disable)")
    parser.add_argument("--focal-gamma", type=float, default=0.0,
                        help="Focal loss gamma for dark humor head (0 = standard CE)")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Label smoothing for dark humor CE")
    parser.add_argument("--branch-drop-probs", nargs=4, type=float, default=None,
                        help="Per-branch drop probs: clip_img clip_txt roberta bilstm")

    # V4: Advanced training features
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Path to checkpoint for warm start (loads weights, fresh optimizer)")
    parser.add_argument("--mixup-alpha", type=float, default=0.0,
                        help="Feature-space mixup alpha (0 = disabled). Recommended: 0.3")
    parser.add_argument("--swa", action="store_true", default=False,
                        help="Enable Stochastic Weight Averaging")
    parser.add_argument("--swa-start", type=int, default=10,
                        help="Epoch to start SWA accumulation (default: 10)")
    parser.add_argument("--threshold-sweep", action="store_true", default=False,
                        help="Run DH threshold sweep on val set after training")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
