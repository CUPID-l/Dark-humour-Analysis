"""
Phase 3/4 — Detailed Evaluation Script
========================================
Produces per-task metrics, confusion matrices, and classification reports.

Usage:
    python -m multimodal.evaluate --checkpoint multimodal/checkpoints/best_model.pt --device cuda
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE / "multimodal" / "results"

# Label names
TARGET_NAMES = ["Normal", "Racist", "Sexist", "Mental Health", 
                "Violence/Death", "Political/Religious", "Disability"]
INTENSITY_NAMES = ["None", "Mild", "Moderate", "High"]
DH_NAMES = ["Clean", "Dark"]


def compute_classification_report(y_true, y_pred, class_names):
    """Compute per-class precision, recall, F1 without sklearn."""
    n_classes = len(class_names)
    report = {}
    
    for c in range(n_classes):
        tp = ((y_pred == c) & (y_true == c)).sum().item()
        fp = ((y_pred == c) & (y_true != c)).sum().item()
        fn = ((y_pred != c) & (y_true == c)).sum().item()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        support = int((y_true == c).sum())
        
        report[class_names[c]] = {
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1": round(f1 * 100, 2),
            "support": support,
        }
    
    # Macro averages
    valid = [v for v in report.values() if v["support"] > 0]
    if valid:
        report["macro_avg"] = {
            "precision": round(np.mean([v["precision"] for v in valid]), 2),
            "recall": round(np.mean([v["recall"] for v in valid]), 2),
            "f1": round(np.mean([v["f1"] for v in valid]), 2),
            "support": sum(v["support"] for v in valid),
        }
    
    # Weighted averages
    total_support = sum(v["support"] for v in valid)
    if total_support > 0 and valid:
        report["weighted_avg"] = {
            "precision": round(sum(v["precision"] * v["support"] for v in valid) / total_support, 2),
            "recall": round(sum(v["recall"] * v["support"] for v in valid) / total_support, 2),
            "f1": round(sum(v["f1"] * v["support"] for v in valid) / total_support, 2),
            "support": total_support,
        }
    
    return report


def compute_confusion_matrix(y_true, y_pred, n_classes):
    """Compute confusion matrix."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true.numpy(), y_pred.numpy()):
        cm[t][p] += 1
    return cm


def print_report(report, title):
    """Pretty-print a classification report."""
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")
    print(f"  {'Class':<22} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Support':>8}")
    print(f"  {'─' * 52}")
    
    for name, metrics in report.items():
        if name in ("macro_avg", "weighted_avg"):
            continue
        print(f"  {name:<22} {metrics['precision']:>5.1f}% {metrics['recall']:>5.1f}% "
              f"{metrics['f1']:>5.1f}% {metrics['support']:>7}")
    
    print(f"  {'─' * 52}")
    if "macro_avg" in report:
        m = report["macro_avg"]
        print(f"  {'Macro Avg':<22} {m['precision']:>5.1f}% {m['recall']:>5.1f}% "
              f"{m['f1']:>5.1f}% {m['support']:>7}")
    if "weighted_avg" in report:
        w = report["weighted_avg"]
        print(f"  {'Weighted Avg':<22} {w['precision']:>5.1f}% {w['recall']:>5.1f}% "
              f"{w['f1']:>5.1f}% {w['support']:>7}")


def print_confusion_matrix(cm, class_names, title):
    """Pretty-print confusion matrix."""
    print(f"\n{'─' * 60}")
    print(f"  Confusion Matrix: {title}")
    print(f"{'─' * 60}")
    
    # Header
    n = len(class_names)
    short_names = [name[:8] for name in class_names]
    header = f"  {'True\\Pred':<10}" + "".join(f"{s:>9}" for s in short_names)
    print(header)
    print(f"  {'─' * (10 + 9 * n)}")
    
    for i in range(n):
        row = f"  {short_names[i]:<10}" + "".join(f"{cm[i][j]:>9}" for j in range(n))
        print(row)


def evaluate_full(args):
    """Full evaluation pipeline."""
    device = torch.device(args.device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  MULTIMODAL DARK HUMOR DETECTION — EVALUATION")
    print("=" * 70)

    # ── Load model ───────────────────────────────────────────────────
    from multimodal.models.fusion import MultimodalDarkHumorModel, MultiTaskLoss
    
    model = MultimodalDarkHumorModel(
        vocab_size=50000,
        use_cached_features=True,
        device=str(device),
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    print(f"  Loaded checkpoint: {args.checkpoint}")
    if "epoch" in checkpoint:
        print(f"  From epoch: {checkpoint['epoch']}")

    # ── Load data ────────────────────────────────────────────────────
    from multimodal.cached_dataset import CachedFeatureDataset
    from torch.utils.data import DataLoader

    split = args.split
    dataset = CachedFeatureDataset(split=split)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, 
                        num_workers=args.num_workers, pin_memory=True)

    # ── Collect predictions ──────────────────────────────────────────
    print(f"\n  Running inference on {split} set ({len(dataset):,} samples)...")

    all_dh_preds = []
    all_dh_labels = []
    all_dh_probs = []
    all_target_preds = []
    all_target_labels = []
    all_intensity_preds = []
    all_intensity_labels = []
    all_risk_preds = []
    all_risk_labels = []

    with torch.no_grad():
        for batch in loader:
            batch_gpu = {
                "clip_image_features": batch["clip_image_features"].to(device),
                "clip_text_features": batch["clip_text_features"].to(device),
                "roberta_features": batch["roberta_features"].to(device),
                "bilstm_ids": batch["bilstm_ids"].to(device),
                "bilstm_mask": batch["bilstm_mask"].to(device),
            }
            outputs = model(batch_gpu, gated=args.gated)

            dh_probs = torch.softmax(outputs["dark_humor_logits"], dim=-1)
            all_dh_probs.append(dh_probs.cpu())
            if args.threshold != 0.5:
                all_dh_preds.append((dh_probs[:, 1] >= args.threshold).long().cpu())
            else:
                all_dh_preds.append(dh_probs.argmax(dim=-1).cpu())
            all_dh_labels.append(batch["dark_humor"])

            all_target_preds.append(outputs["target_logits"].argmax(dim=-1).cpu())
            all_target_labels.append(batch["target"])
            all_intensity_preds.append(outputs["intensity_logits"].argmax(dim=-1).cpu())
            all_intensity_labels.append(batch["intensity"])
            all_risk_preds.append(outputs["risk_score"].cpu())
            all_risk_labels.append(batch["risk_score"])

    # Concatenate
    dh_preds = torch.cat(all_dh_preds)
    dh_labels = torch.cat(all_dh_labels)
    dh_probs = torch.cat(all_dh_probs)
    target_preds = torch.cat(all_target_preds)
    target_labels = torch.cat(all_target_labels)
    intensity_preds = torch.cat(all_intensity_preds)
    intensity_labels = torch.cat(all_intensity_labels)
    risk_preds = torch.cat(all_risk_preds)
    risk_labels = torch.cat(all_risk_labels)

    dark_mask = (dh_labels == 1)

    # ── Reports ──────────────────────────────────────────────────────
    # 1. Dark Humor Detection
    dh_report = compute_classification_report(dh_labels, dh_preds, DH_NAMES)
    print_report(dh_report, "Dark Humor Detection (Binary)")
    
    dh_cm = compute_confusion_matrix(dh_labels, dh_preds, 2)
    print_confusion_matrix(dh_cm, DH_NAMES, "Dark Humor")

    # 2. Target Classification (dark humor samples only)
    if dark_mask.any():
        target_report = compute_classification_report(
            target_labels[dark_mask], target_preds[dark_mask], TARGET_NAMES
        )
        print_report(target_report, "Target Classification (Dark Humor Only)")
        
        target_cm = compute_confusion_matrix(
            target_labels[dark_mask], target_preds[dark_mask], 7
        )
        print_confusion_matrix(target_cm, TARGET_NAMES, "Target")

    # 3. Intensity Classification (dark humor samples only)
    if dark_mask.any():
        intensity_report = compute_classification_report(
            intensity_labels[dark_mask], intensity_preds[dark_mask], INTENSITY_NAMES
        )
        print_report(intensity_report, "Intensity Classification (Dark Humor Only)")
        
        intensity_cm = compute_confusion_matrix(
            intensity_labels[dark_mask], intensity_preds[dark_mask], 4
        )
        print_confusion_matrix(intensity_cm, INTENSITY_NAMES, "Intensity")

    # 4. Risk Score (dark humor samples only)
    if dark_mask.any():
        risk_mae = (risk_preds[dark_mask] - risk_labels[dark_mask]).abs().mean().item()
        risk_rmse = ((risk_preds[dark_mask] - risk_labels[dark_mask]) ** 2).mean().sqrt().item()
        risk_corr = np.corrcoef(
            risk_preds[dark_mask].numpy(), risk_labels[dark_mask].numpy()
        )[0, 1] if dark_mask.sum() > 1 else 0
        
        print(f"\n{'─' * 60}")
        print(f"  Risk Score Regression (Dark Humor Only)")
        print(f"{'─' * 60}")
        print(f"  MAE:         {risk_mae:.4f}")
        print(f"  RMSE:        {risk_rmse:.4f}")
        print(f"  Correlation: {risk_corr:.4f}")

    # ── Save results ─────────────────────────────────────────────────
    results = {
        "split": split,
        "n_samples": len(dataset),
        "dark_humor": dh_report,
        "target": target_report if dark_mask.any() else {},
        "intensity": intensity_report if dark_mask.any() else {},
        "risk": {
            "mae": risk_mae if dark_mask.any() else None,
            "rmse": risk_rmse if dark_mask.any() else None,
            "correlation": risk_corr if dark_mask.any() else None,
        },
        "confusion_matrices": {
            "dark_humor": dh_cm.tolist(),
            "target": target_cm.tolist() if dark_mask.any() else None,
            "intensity": intensity_cm.tolist() if dark_mask.any() else None,
        },
        "gated_inference": args.gated,
    }

    out_path = RESULTS_DIR / f"eval_{split}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {out_path}")

    # ── Threshold Sweep (optional) ─────────────────────────────────
    if args.threshold_sweep:
        print(f"\n  Running threshold sweep on {split} set...")
        thresholds = np.arange(0.30, 0.71, 0.02)
        best_f1, best_thresh = 0.0, 0.5
        sweep_results = []

        for thresh in thresholds:
            preds = (dh_probs[:, 1] >= thresh).long()
            tp = ((preds == 1) & (dh_labels == 1)).sum().float()
            fp = ((preds == 1) & (dh_labels == 0)).sum().float()
            fn = ((preds == 0) & (dh_labels == 1)).sum().float()
            tn = ((preds == 0) & (dh_labels == 0)).sum().float()
            prec = (tp / (tp + fp + 1e-8)).item()
            rec = (tp / (tp + fn + 1e-8)).item()
            f1 = 2 * prec * rec / (prec + rec + 1e-8)
            cr = (tn / (tn + fp + 1e-8)).item()
            sweep_results.append({
                "threshold": round(float(thresh), 2),
                "f1": round(f1 * 100, 2),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "clean_recall": round(cr * 100, 2),
            })
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = float(thresh)

        print(f"\n  {'Threshold':>10} {'F1':>7} {'Prec':>7} {'Recall':>7} {'CleanRec':>9}")
        print(f"  {'─'*42}")
        for r in sweep_results:
            marker = " ★" if abs(r["threshold"] - best_thresh) < 0.005 else ""
            print(f"  {r['threshold']:>10.2f} {r['f1']:>6.1f}% {r['precision']:>6.1f}% "
                  f"{r['recall']:>6.1f}% {r['clean_recall']:>8.1f}%{marker}")
        print(f"\n  Optimal threshold: {best_thresh:.2f} → F1={best_f1*100:.2f}%")

        results["threshold_sweep"] = sweep_results
        results["optimal_threshold"] = best_thresh
        # Re-save with sweep data
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate multimodal model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to best_model.pt checkpoint")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--gated", action="store_true",
                        help="Use gated inference (zero target/intensity/risk for non-dark)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="DH classification threshold (default: 0.5 = argmax)")
    parser.add_argument("--threshold-sweep", action="store_true",
                        help="Sweep thresholds 0.30-0.70 and report optimal")
    args = parser.parse_args()
    evaluate_full(args)


if __name__ == "__main__":
    main()
