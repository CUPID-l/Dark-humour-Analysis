"""
Phase 4 — Result Visualization & Report Generation
====================================================
Generates publication-quality plots from RESULTS/ folder:
  1. Training curves (loss + accuracy over epochs)
  2. Confusion matrices (dark humor, target, intensity)
  3. Ablation study comparison bar chart
  4. Per-class F1 scores bar chart
  5. Summary statistics table

Usage:
    python visualize_results.py
    
Outputs saved to: RESULTS/plots/
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ─── Config ──────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent
RESULTS_DIR = BASE / "RESULTS"
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# Colors
PALETTE = {
    "primary": "#4C72B0",
    "secondary": "#DD8452",
    "tertiary": "#55A868",
    "quaternary": "#C44E52",
    "quinary": "#8172B3",
    "senary": "#937860",
    "bg": "#FAFAFA",
    "grid": "#E0E0E0",
}

TARGET_NAMES = ["Normal", "Racist", "Sexist", "Mental Health",
                "Violence/Death", "Political/Religious", "Disability"]
INTENSITY_NAMES = ["None", "Mild", "Moderate", "High"]
DH_NAMES = ["Clean", "Dark"]

ABLATION_DISPLAY = {
    "full": "Full Model\n(All 4 branches)",
    "no_bilstm": "No BiLSTM\n(CLIP+RoBERTa)",
    "no_clip": "No CLIP\n(RoBERTa+BiLSTM)",
    "no_roberta": "No RoBERTa\n(CLIP+BiLSTM)",
    "bilstm_only": "BiLSTM Only\n(From Scratch)",
}


def setup_style():
    """Set publication-quality matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.color": "#CCCCCC",
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
    })


def load_results():
    """Load all result JSONs."""
    results = {}
    for name in ["training_results", "evaluation_results", "ablation_results"]:
        path = RESULTS_DIR / f"{name}.json"
        if path.exists():
            with open(path, "r") as f:
                results[name] = json.load(f)
        else:
            print(f"  WARNING: {name}.json not found")
    return results


# ─── Plot 1: Training Curves ────────────────────────────────────────────────

def plot_training_curves(training_data: dict):
    """Plot training and validation loss + accuracy curves."""
    train_hist = training_data["history"]["train"]
    val_hist = training_data["history"]["val"]
    best_epoch = training_data["best_epoch"]
    
    epochs_train = list(range(1, len(train_hist) + 1))
    epochs_val = list(range(1, len(val_hist) + 1))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Training Progress — Multimodal Dark Humor Detection", 
                 fontsize=16, fontweight="bold", y=1.02)

    # 1a. Total Loss
    ax = axes[0, 0]
    ax.plot(epochs_train, [e["total"] for e in train_hist], "o-", 
            color=PALETTE["primary"], label="Train", linewidth=2, markersize=5)
    ax.plot(epochs_val, [e["total"] for e in val_hist], "s-", 
            color=PALETTE["secondary"], label="Val", linewidth=2, markersize=5)
    ax.axvline(best_epoch, color=PALETTE["quaternary"], linestyle="--", alpha=0.6, label=f"Best (epoch {best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Total Loss")
    ax.set_title("Total Loss")
    ax.legend()

    # 1b. Per-task Loss (train)
    ax = axes[0, 1]
    task_colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["tertiary"], PALETTE["quaternary"]]
    for task, color in zip(["dark_humor", "target", "intensity", "risk"], task_colors):
        ax.plot(epochs_train, [e[task] for e in train_hist], "o-", 
                color=color, label=task.replace("_", " ").title(), linewidth=1.5, markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Per-Task Training Loss")
    ax.legend(fontsize=9)

    # 1c. Dark Humor Accuracy
    ax = axes[1, 0]
    ax.plot(epochs_train, [e["dh_accuracy"] for e in train_hist], "o-",
            color=PALETTE["primary"], label="Train Acc", linewidth=2, markersize=5)
    ax.plot(epochs_val, [e["dh_accuracy"] for e in val_hist], "s-",
            color=PALETTE["secondary"], label="Val Acc", linewidth=2, markersize=5)
    ax.axvline(best_epoch, color=PALETTE["quaternary"], linestyle="--", alpha=0.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Dark Humor Detection Accuracy")
    ax.legend()

    # 1d. Val F1 + Precision + Recall
    ax = axes[1, 1]
    ax.plot(epochs_val, [e["dh_f1"] for e in val_hist], "o-",
            color=PALETTE["primary"], label="F1", linewidth=2, markersize=5)
    ax.plot(epochs_val, [e["dh_precision"] for e in val_hist], "^-",
            color=PALETTE["tertiary"], label="Precision", linewidth=1.5, markersize=4)
    ax.plot(epochs_val, [e["dh_recall"] for e in val_hist], "v-",
            color=PALETTE["quaternary"], label="Recall", linewidth=1.5, markersize=4)
    ax.axvline(best_epoch, color=PALETTE["quaternary"], linestyle="--", alpha=0.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score (%)")
    ax.set_title("Validation Dark Humor Metrics")
    ax.legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "training_curves.png")
    plt.close()
    print("  [saved] training_curves.png")


# ─── Plot 2: Confusion Matrices ─────────────────────────────────────────────

def plot_confusion_matrices(eval_data: dict):
    """Plot confusion matrices for all tasks."""
    cms = eval_data["confusion_matrices"]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Test Set Confusion Matrices", fontsize=16, fontweight="bold", y=1.02)

    # Dark Humor
    ax = axes[0]
    cm = np.array(cms["dark_humor"])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    ax.set_title("Dark Humor Detection")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(DH_NAMES)
    ax.set_yticklabels(DH_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            color = "white" if cm_norm[i, j] > 50 else "black"
            ax.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]:.1f}%)",
                    ha="center", va="center", color=color, fontsize=11)

    # Target (7-class)
    ax = axes[1]
    cm = np.array(cms["target"])
    cm_norm = np.zeros_like(cm, dtype=float)
    for i in range(cm.shape[0]):
        row_sum = cm[i].sum()
        if row_sum > 0:
            cm_norm[i] = cm[i] / row_sum * 100
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Oranges", vmin=0, vmax=100)
    ax.set_title("Target Category (Dark samples)")
    short_target = ["Norm", "Rac", "Sex", "MH", "V/D", "P/R", "Dis"]
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(short_target, rotation=45, ha="right")
    ax.set_yticklabels(short_target)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(7):
        for j in range(7):
            if cm[i, j] > 0:
                color = "white" if cm_norm[i, j] > 50 else "black"
                ax.text(j, i, f"{cm[i,j]}", ha="center", va="center",
                        color=color, fontsize=8)

    # Intensity (4-class)
    ax = axes[2]
    cm = np.array(cms["intensity"])
    cm_norm = np.zeros_like(cm, dtype=float)
    for i in range(cm.shape[0]):
        row_sum = cm[i].sum()
        if row_sum > 0:
            cm_norm[i] = cm[i] / row_sum * 100
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Greens", vmin=0, vmax=100)
    ax.set_title("Intensity Level (Dark samples)")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(INTENSITY_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(INTENSITY_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(4):
        for j in range(4):
            if cm[i, j] > 0:
                color = "white" if cm_norm[i, j] > 50 else "black"
                ax.text(j, i, f"{cm[i,j]}", ha="center", va="center",
                        color=color, fontsize=10)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrices.png")
    plt.close()
    print("  [saved] confusion_matrices.png")


# ─── Plot 3: Per-Class F1 Scores ────────────────────────────────────────────

def plot_per_class_f1(eval_data: dict):
    """Plot per-class F1 scores for all classification tasks."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Per-Class F1 Scores on Test Set", fontsize=16, fontweight="bold", y=1.02)

    # Dark Humor
    ax = axes[0]
    dh = eval_data["dark_humor"]
    classes = ["Clean", "Dark"]
    f1s = [dh[c]["f1"] for c in classes]
    supports = [dh[c]["support"] for c in classes]
    bars = ax.bar(classes, f1s, color=[PALETTE["tertiary"], PALETTE["quaternary"]], 
                  edgecolor="white", linewidth=1.5)
    for bar, f1, sup in zip(bars, f1s, supports):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{f1:.1f}%\n(n={sup})", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("Dark Humor Detection")
    ax.set_ylim(0, 80)

    # Target
    ax = axes[1]
    tgt = eval_data["target"]
    f1s = [tgt[c]["f1"] for c in TARGET_NAMES]
    supports = [tgt[c]["support"] for c in TARGET_NAMES]
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["tertiary"],
              PALETTE["quaternary"], PALETTE["quinary"], PALETTE["senary"], "#64B5F6"]
    bars = ax.bar(range(7), f1s, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_xticks(range(7))
    ax.set_xticklabels([n.replace("/", "/\n") for n in TARGET_NAMES], rotation=45, ha="right", fontsize=8)
    for bar, f1, sup in zip(bars, f1s, supports):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{f1:.1f}%\n({sup})", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("Target Category")
    ax.set_ylim(0, 85)

    # Intensity
    ax = axes[2]
    ints = eval_data["intensity"]
    active_names = ["Mild", "Moderate", "High"]  # skip None (0 support)
    f1s = [ints[c]["f1"] for c in active_names]
    supports = [ints[c]["support"] for c in active_names]
    colors_int = [PALETTE["tertiary"], PALETTE["secondary"], PALETTE["quaternary"]]
    bars = ax.bar(active_names, f1s, color=colors_int, edgecolor="white", linewidth=1.5)
    for bar, f1, sup in zip(bars, f1s, supports):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{f1:.1f}%\n(n={sup})", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("Intensity Level")
    ax.set_ylim(0, 75)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "per_class_f1.png")
    plt.close()
    print("  [saved] per_class_f1.png")


# ─── Plot 4: Ablation Study ─────────────────────────────────────────────────

def plot_ablation(ablation_data: dict):
    """Plot ablation study comparison."""
    variants = ["full", "no_bilstm", "no_clip", "no_roberta", "bilstm_only"]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle("Ablation Study — Branch Contribution Analysis", 
                 fontsize=16, fontweight="bold", y=1.02)

    x = np.arange(len(variants))
    width = 0.6
    labels = [ABLATION_DISPLAY[v] for v in variants]

    # Colors: full=blue, others=lighter
    colors = [PALETTE["primary"]] + [PALETTE["secondary"]]*3 + [PALETTE["quaternary"]]

    # 4a. Dark Humor F1
    ax = axes[0]
    f1s = [ablation_data[v]["test_metrics"]["dh_f1"] for v in variants]
    bars = ax.bar(x, f1s, width, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("Dark Humor F1")
    ax.set_ylim(60, 72)

    # 4b. Target Accuracy
    ax = axes[1]
    accs = [ablation_data[v]["test_metrics"]["target_accuracy"] for v in variants]
    bars = ax.bar(x, accs, width, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Target Classification Accuracy")
    ax.set_ylim(74, 84)

    # 4c. Trainable Params
    ax = axes[2]
    params = [ablation_data[v]["n_params"] / 1e6 for v in variants]
    bars = ax.bar(x, params, width, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, params):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{val:.1f}M", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Parameters (Millions)")
    ax.set_title("Trainable Parameters")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "ablation_study.png")
    plt.close()
    print("  [saved] ablation_study.png")


# ─── Plot 5: Ablation Training Curves ───────────────────────────────────────

def plot_ablation_curves(ablation_data: dict):
    """Plot validation F1 over epochs for each ablation variant."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    variant_colors = {
        "full": PALETTE["primary"],
        "no_bilstm": PALETTE["secondary"],
        "no_clip": PALETTE["tertiary"],
        "no_roberta": PALETTE["quinary"],
        "bilstm_only": PALETTE["quaternary"],
    }
    variant_labels = {
        "full": "Full (All 4 branches)",
        "no_bilstm": "No BiLSTM (CLIP+RoBERTa)",
        "no_clip": "No CLIP (RoBERTa+BiLSTM)",
        "no_roberta": "No RoBERTa (CLIP+BiLSTM)",
        "bilstm_only": "BiLSTM Only (From Scratch)",
    }

    for variant in ["full", "no_bilstm", "no_clip", "no_roberta", "bilstm_only"]:
        if variant not in ablation_data:
            continue
        hist = ablation_data[variant]["history"]
        epochs = [h["epoch"] for h in hist]
        f1s = [h["val_dh_f1"] for h in hist]
        best_ep = ablation_data[variant]["best_epoch"]
        best_f1 = ablation_data[variant]["best_val_f1"]
        
        ax.plot(epochs, f1s, "o-", color=variant_colors[variant],
                label=variant_labels[variant], linewidth=2, markersize=5)
        ax.plot(best_ep, best_f1, "*", color=variant_colors[variant],
                markersize=15, zorder=5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Dark Humor F1 (%)")
    ax.set_title("Ablation Study — Validation F1 Over Epochs", fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_ylim(55, 72)
    
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "ablation_curves.png")
    plt.close()
    print("  [saved] ablation_curves.png")


# ─── Summary Table ───────────────────────────────────────────────────────────

def generate_summary(results: dict):
    """Generate a text summary of all results."""
    lines = []
    lines.append("=" * 70)
    lines.append("MULTIMODAL DARK HUMOR DETECTION — RESULTS SUMMARY")
    lines.append("=" * 70)
    
    if "training_results" in results:
        tr = results["training_results"]
        lines.append(f"\n--- Training ---")
        lines.append(f"Epochs trained:     {len(tr['history']['train'])}")
        lines.append(f"Best epoch:         {tr['best_epoch']}")
        lines.append(f"Best val F1:        {tr['best_val_f1']:.2f}%")
        tm = tr["test_metrics"]
        lines.append(f"\n--- Test Set Performance ---")
        lines.append(f"Dark Humor Accuracy: {tm['dh_accuracy']:.2f}%")
        lines.append(f"Dark Humor F1:       {tm['dh_f1']:.2f}%")
        lines.append(f"Dark Humor Precision: {tm['dh_precision']:.2f}%")
        lines.append(f"Dark Humor Recall:   {tm['dh_recall']:.2f}%")
        lines.append(f"Target Accuracy:     {tm['target_accuracy']:.2f}%")
        lines.append(f"Intensity Accuracy:  {tm['intensity_accuracy']:.2f}%")
        lines.append(f"Risk MAE:            {tm['risk_mae']:.4f}")

    if "evaluation_results" in results:
        ev = results["evaluation_results"]
        lines.append(f"\n--- Detailed Evaluation (n={ev['n_samples']}) ---")
        lines.append(f"\nDark Humor Classification:")
        for cls in ["Clean", "Dark"]:
            d = ev["dark_humor"][cls]
            lines.append(f"  {cls:>8}: P={d['precision']:.1f}%  R={d['recall']:.1f}%  F1={d['f1']:.1f}%  (n={d['support']})")
        
        lines.append(f"\nTarget Classification (dark samples only):")
        for cls in TARGET_NAMES:
            d = ev["target"][cls]
            lines.append(f"  {cls:>20}: P={d['precision']:.1f}%  R={d['recall']:.1f}%  F1={d['f1']:.1f}%  (n={d['support']})")
        
        lines.append(f"\nIntensity Classification (dark samples only):")
        for cls in ["Mild", "Moderate", "High"]:
            d = ev["intensity"][cls]
            lines.append(f"  {cls:>10}: P={d['precision']:.1f}%  R={d['recall']:.1f}%  F1={d['f1']:.1f}%  (n={d['support']})")
        
        lines.append(f"\nRisk Score Regression:")
        r = ev["risk"]
        lines.append(f"  MAE:         {r['mae']:.4f}")
        lines.append(f"  RMSE:        {r['rmse']:.4f}")
        lines.append(f"  Correlation: {r['correlation']:.4f}")

    if "ablation_results" in results:
        ab = results["ablation_results"]
        lines.append(f"\n--- Ablation Study ---")
        lines.append(f"{'Variant':<20} {'Branches':<30} {'DH F1':>8} {'Tgt Acc':>8} {'Params':>10}")
        lines.append("-" * 78)
        for v in ["full", "no_bilstm", "no_clip", "no_roberta", "bilstm_only"]:
            if v not in ab:
                continue
            d = ab[v]
            tm = d["test_metrics"]
            lines.append(f"{v:<20} {d['branches']:<30} {tm['dh_f1']:>7.2f}% {tm['target_accuracy']:>7.2f}% {d['n_params']/1e6:>8.1f}M")
        
        # Compute deltas from full
        if "full" in ab:
            full_f1 = ab["full"]["test_metrics"]["dh_f1"]
            lines.append(f"\nBranch contributions (delta from full model F1 = {full_f1:.2f}%):")
            for v in ["no_bilstm", "no_clip", "no_roberta", "bilstm_only"]:
                if v not in ab:
                    continue
                delta = ab[v]["test_metrics"]["dh_f1"] - full_f1
                direction = "+" if delta >= 0 else ""
                lines.append(f"  Remove {v.replace('no_', '').replace('_', ' ').title():>12}: {direction}{delta:.2f}% F1")

    lines.append("\n" + "=" * 70)
    summary = "\n".join(lines)
    
    # Save
    with open(RESULTS_DIR / "SUMMARY.txt", "w") as f:
        f.write(summary)
    print("  [saved] SUMMARY.txt")
    
    return summary


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("Generating Result Visualizations")
    print("=" * 50)
    
    setup_style()
    results = load_results()
    
    if "training_results" in results:
        print("\n[1/5] Training curves...")
        plot_training_curves(results["training_results"])
    
    if "evaluation_results" in results:
        print("[2/5] Confusion matrices...")
        plot_confusion_matrices(results["evaluation_results"])
        print("[3/5] Per-class F1 scores...")
        plot_per_class_f1(results["evaluation_results"])
    
    if "ablation_results" in results:
        print("[4/5] Ablation study chart...")
        plot_ablation(results["ablation_results"])
        print("[4b/5] Ablation training curves...")
        plot_ablation_curves(results["ablation_results"])
    
    print("[5/5] Summary report...")
    summary = generate_summary(results)
    print("\n" + summary)
    
    print(f"\nAll plots saved to: {PLOTS_DIR}")
    print("Done!")


if __name__ == "__main__":
    main()
