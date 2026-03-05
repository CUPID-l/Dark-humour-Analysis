"""
Kaggle Training Script — Multimodal Dark Humor Detection v4 (FINAL)
=====================================================================
SELF-CONTAINED: Does NOT call train_multimodal.py via subprocess.
Implements V4 training loop directly with Python imports.
Works with the OLD colab_package.zip already on Kaggle — no re-upload needed.

Setup:
    1. Upload colab_package.zip + all_images.tar as a Kaggle Dataset
    2. (Optional) Also upload V3 best_model.pt for warm start
    3. New Notebook → Settings → Accelerator: GPU T4 x2 → Persistence: Files
    4. Add Data → your dataset(s)
    5. Paste this script in a cell and run

V4 Strategy — push to architecture's theoretical ceiling (~67-68% test F1):
    - NO HP search (use V3 winner's config as base)
    - Warm start from V3 best_model.pt (skip random init exploration)
    - Feature-space mixup (alpha=0.3): regularization by interpolating cached features
    - SWA (Stochastic Weight Averaging): average weights from epoch 10+ to smooth oscillations
    - Threshold optimization: sweep DH thresholds 0.30-0.70 on val set, pick optimal
    - Micro LR (5e-6) + no restarts → gentle fine-tuning from converged model
    - Patience=50 (effectively disabled) → let SWA collect enough epochs

If V4 doesn't beat V3 test F1 (65.52%), we stick with V3.
"""

import os
import sys
import subprocess
import zipfile
import tarfile
import shutil
import time
import json
import numpy as np
import torch
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════════
#  PATHS
# ═══════════════════════════════════════════════════════════════════════════════

KAGGLE_INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
PROJECT_DIR = WORK / "project"
IMAGES_DIR = WORK / "all_images"

CACHE_BATCH_SIZE = 64
MAX_OOM_RETRIES = 3

# ═══════════════════════════════════════════════════════════════════════════════
#  V4 TRAINING CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

V4 = {
    # V3 gentle winner base:
    "lr":               5e-6,
    "warmup_epochs":    2,
    "focal_gamma":      0.0,
    "label_smoothing":  0.04,
    "modality_dropout": 0.18,
    "branch_drop_probs": [0.08, 0.08, 0.20, 0.06],
    "aux_weight":       0.3,
    "weight_decay":     0.06,
    "dropout":          0.3,
    "grad_clip":        1.0,
    # V4 additions:
    "epochs":           30,
    "patience":         50,       # effectively disabled — let SWA collect
    "batch_size":       256,
    "mixup_alpha":      0.3,
    "swa_start":        10,
    "T_0":              30,       # one full cosine cycle, no restarts
    "save_every":       5,
    # Task loss weights:
    "w_dh":             1.0,
    "w_target":         0.5,
    "w_intensity":      0.3,
    "w_risk":           0.2,
}


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def banner(text):
    print(f"\n{'=' * 70}")
    print(f"  {text}")
    print(f"{'=' * 70}\n")


def run(cmd, cwd=None, env=None, check=True):
    print(f"\n  $ {cmd}\n")
    rc = subprocess.run(cmd, shell=True, cwd=cwd, env=env, check=False).returncode
    if check and rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {cmd}")
    return rc


def make_env():
    e = os.environ.copy()
    e["PYTHONPATH"] = str(PROJECT_DIR)
    return e


def find_dataset_contents():
    """Find project source, images, and V3 checkpoint in /kaggle/input/."""
    project_src = None
    images_src = None
    checkpoint_path = None

    print("  Scanning /kaggle/input/ ...")
    for p in sorted(KAGGLE_INPUT.rglob("*")):
        depth = len(p.relative_to(KAGGLE_INPUT).parts)
        if depth <= 3:
            tag = "DIR" if p.is_dir() else f"{p.stat().st_size / 1024 / 1024:.1f}MB"
            print(f"    {'  ' * depth}{p.name}/  " if p.is_dir()
                  else f"    {'  ' * depth}{p.name}  ({tag})")

    for dataset_dir in KAGGLE_INPUT.iterdir():
        if not dataset_dir.is_dir():
            continue

        # Check for extracted project (multimodal/__init__.py)
        for root, dirs, files in os.walk(dataset_dir):
            depth = len(Path(root).relative_to(dataset_dir).parts)
            if depth > 3:
                dirs.clear()
                continue
            if "multimodal" in dirs and (Path(root) / "multimodal" / "__init__.py").exists():
                project_src = Path(root)

        # Check for colab_package.zip
        if not project_src:
            for root, dirs, files in os.walk(dataset_dir):
                for f in files:
                    if f == "colab_package.zip":
                        print(f"\n  Found un-extracted zip: {Path(root) / f}")
                        extract_to = WORK / "project"
                        extract_to.mkdir(parents=True, exist_ok=True)
                        with zipfile.ZipFile(Path(root) / f, "r") as zf:
                            zf.extractall(extract_to)
                        project_src = extract_to

        # Check for images directory
        for root, dirs, files in os.walk(dataset_dir):
            depth = len(Path(root).relative_to(dataset_dir).parts)
            if depth > 3:
                dirs.clear()
                continue
            if Path(root).name == "all_images":
                images_src = Path(root)
                break
            jpgs = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if len(jpgs) > 1000:
                images_src = Path(root)
                break

        # Check for images tar
        if not images_src:
            for root, dirs, files in os.walk(dataset_dir):
                for f in files:
                    if f == "all_images.tar":
                        print(f"\n  Extracting images tar...")
                        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                        with tarfile.open(Path(root) / f, "r") as tf:
                            tf.extractall(IMAGES_DIR)
                        images_src = IMAGES_DIR
                        break

        # Check for V3 checkpoint (best_model.pt > 10MB)
        for root, dirs, files in os.walk(dataset_dir):
            depth = len(Path(root).relative_to(dataset_dir).parts)
            if depth > 4:
                dirs.clear()
                continue
            for f in files:
                if f == "best_model.pt":
                    candidate = Path(root) / f
                    sz = candidate.stat().st_size / (1024 * 1024)
                    if sz > 10:
                        checkpoint_path = candidate
                        print(f"\n  Found V3 checkpoint: {candidate} ({sz:.1f} MB)")

    return project_src, images_src, checkpoint_path


def run_with_oom_retry(build_cmd_fn, step_name, initial_bs, cwd=None, env=None):
    bs = initial_bs
    for attempt in range(1 + MAX_OOM_RETRIES):
        cmd = build_cmd_fn(bs)
        print(f"\n  $ {cmd}\n")
        rc = subprocess.run(cmd, shell=True, cwd=cwd, env=env, check=False).returncode
        if rc == 0:
            return True, bs
        if attempt < MAX_OOM_RETRIES:
            new_bs = max(8, bs // 2)
            print(f"\n  ⚠ {step_name} failed. Reducing batch: {bs} → {new_bs}")
            subprocess.run('python -c "import torch; torch.cuda.empty_cache()"',
                           shell=True, check=False)
            bs = new_bs
        else:
            print(f"\n  ✗ {step_name} failed after {1 + MAX_OOM_RETRIES} attempts.")
            return False, bs
    return False, bs


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 1: SETUP
# ═══════════════════════════════════════════════════════════════════════════════

def step_setup():
    banner("STEP 1: SETUP")

    import torch
    print(f"  Python:  {sys.version.split()[0]}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA:    {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        for i in range(n_gpu):
            props = torch.cuda.get_device_properties(i)
            mem = getattr(props, 'total_memory', None) or getattr(props, 'total_mem', 0)
            print(f"  GPU {i}:   {torch.cuda.get_device_name(i)} "
                  f"({mem / 1024**3:.1f} GB)")
        print(f"  GPUs:    {n_gpu}")
    print(f"  Disk:    {shutil.disk_usage(WORK).free / 1024**3:.1f} GB free\n")

    project_src, images_src, checkpoint_path = find_dataset_contents()

    if not project_src:
        print("  ✗ Project files not found!")
        return False, None
    if not images_src:
        print("  ✗ Image files not found!")
        return False, None

    print(f"\n  Project:    {project_src}")
    print(f"  Images:     {images_src}")
    print(f"  V3 ckpt:    {checkpoint_path or 'NOT FOUND (train from scratch)'}")

    if PROJECT_DIR.exists() and (PROJECT_DIR / "multimodal").exists():
        print(f"  Project already at {PROJECT_DIR}")
    else:
        shutil.copytree(project_src, PROJECT_DIR, dirs_exist_ok=True)

    if not (IMAGES_DIR.exists() or IMAGES_DIR.is_symlink()):
        IMAGES_DIR.symlink_to(images_src)

    v3_ckpt_dest = None
    if checkpoint_path:
        v3_ckpt_dest = PROJECT_DIR / "multimodal" / "checkpoints" / "v3_best_model.pt"
        v3_ckpt_dest.parent.mkdir(parents=True, exist_ok=True)
        if not v3_ckpt_dest.exists():
            shutil.copy2(checkpoint_path, v3_ckpt_dest)
            print(f"  Copied V3 checkpoint → {v3_ckpt_dest}")

    # Install CLIP
    run("pip install git+https://github.com/openai/CLIP.git -q", check=False)
    run("pip install ftfy regex safetensors -q", check=False)

    print("\n  ✓ SETUP COMPLETE")
    return True, str(v3_ckpt_dest) if v3_ckpt_dest else None


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 2: CACHE FEATURES (subprocess — this part works fine with old code)
# ═══════════════════════════════════════════════════════════════════════════════

def step_cache():
    banner("STEP 2: CACHE FROZEN FEATURES")

    env = make_env()
    cache_dir = PROJECT_DIR / "data" / "feature_cache"
    expected = [f"{e}_{s}.pt" for e in ("clip_image", "clip_text", "roberta")
                for s in ("train", "val", "test")]

    if cache_dir.exists() and all((cache_dir / f).exists() for f in expected):
        print("  All 9 cache files exist. Skipping.")
        return True

    def build_cmd(bs):
        return (
            f'python -m multimodal.cache_features '
            f'--device cuda --batch-size {bs} --num-workers 4 '
            f'--force --splits train val test '
            f'--image-root "{IMAGES_DIR}"'
        )

    ok, final_bs = run_with_oom_retry(build_cmd, "cache_features", CACHE_BATCH_SIZE,
                                       cwd=str(PROJECT_DIR), env=env)
    if not ok:
        return False

    print(f"  ✓ CACHING COMPLETE (batch_size={final_bs})")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  EVALUATION HELPERS (inline — no dependency on evaluate.py CLI)
# ═══════════════════════════════════════════════════════════════════════════════

def _batch_to_device(batch, device):
    """Move a batch dict to device (only the tensor keys the model needs)."""
    return {
        "clip_image_features": batch["clip_image_features"].to(device),
        "clip_text_features": batch["clip_text_features"].to(device),
        "roberta_features": batch["roberta_features"].to(device),
        "bilstm_ids": batch["bilstm_ids"].to(device),
        "bilstm_mask": batch["bilstm_mask"].to(device),
    }


def _labels_from_batch(batch, device):
    """Extract label tensors from batch, move to device."""
    return {
        "dark_humor": batch["dark_humor"].to(device),
        "target": batch["target"].to(device),
        "intensity": batch["intensity"].to(device),
        "risk_score": batch["risk_score"].to(device),
    }


def _compute_dh_metrics(dh_preds, dh_labels):
    """Compute DH binary classification metrics from prediction & label tensors."""
    import torch
    tp = ((dh_preds == 1) & (dh_labels == 1)).sum().float()
    fp = ((dh_preds == 1) & (dh_labels == 0)).sum().float()
    fn = ((dh_preds == 0) & (dh_labels == 1)).sum().float()
    tn = ((dh_preds == 0) & (dh_labels == 0)).sum().float()
    prec = (tp / (tp + fp + 1e-8)).item()
    rec = (tp / (tp + fn + 1e-8)).item()
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    clean_rec = (tn / (tn + fp + 1e-8)).item()
    acc = ((dh_preds == dh_labels).float().mean().item()) * 100
    return {
        "dh_accuracy": acc,
        "dh_f1": f1 * 100,
        "dh_precision": prec * 100,
        "dh_recall": rec * 100,
        "dh_clean_recall": clean_rec * 100,
    }


@torch.no_grad()
def _evaluate_split(model, loader, criterion, device):
    """Full evaluation on a split. Returns metrics dict with losses + all scores."""
    import torch
    model.eval()
    total_losses = {"total": 0, "dark_humor": 0, "target": 0,
                    "intensity": 0, "risk": 0, "aux_branches": 0}
    n_batches = 0

    all_dh_preds, all_dh_labels = [], []
    all_tgt_preds, all_tgt_labels = [], []
    all_int_preds, all_int_labels = [], []
    all_risk_preds, all_risk_labels = [], []

    for batch in loader:
        batch_gpu = _batch_to_device(batch, device)
        labels = _labels_from_batch(batch, device)
        tier_weights = batch["tier_weight"].to(device)

        outputs = model(batch_gpu)
        _, loss_dict = criterion(outputs, labels, tier_weights=tier_weights)

        for k in total_losses:
            total_losses[k] += loss_dict[k]
        n_batches += 1

        all_dh_preds.append(outputs["dark_humor_logits"].argmax(dim=-1).cpu())
        all_dh_labels.append(labels["dark_humor"].cpu())
        all_tgt_preds.append(outputs["target_logits"].argmax(dim=-1).cpu())
        all_tgt_labels.append(labels["target"].cpu())
        all_int_preds.append(outputs["intensity_logits"].argmax(dim=-1).cpu())
        all_int_labels.append(labels["intensity"].cpu())
        all_risk_preds.append(outputs["risk_score"].cpu())
        all_risk_labels.append(labels["risk_score"].cpu())

    avg_losses = {k: v / max(n_batches, 1) for k, v in total_losses.items()}

    dh_preds = torch.cat(all_dh_preds)
    dh_labels = torch.cat(all_dh_labels)
    dark_mask = (dh_labels == 1)

    dh_metrics = _compute_dh_metrics(dh_preds, dh_labels)

    tgt_preds = torch.cat(all_tgt_preds)
    tgt_labels = torch.cat(all_tgt_labels)
    int_preds = torch.cat(all_int_preds)
    int_labels = torch.cat(all_int_labels)
    risk_preds = torch.cat(all_risk_preds)
    risk_labels = torch.cat(all_risk_labels)

    tgt_acc = (tgt_preds[dark_mask] == tgt_labels[dark_mask]).float().mean().item() * 100 if dark_mask.any() else 0
    int_acc = (int_preds[dark_mask] == int_labels[dark_mask]).float().mean().item() * 100 if dark_mask.any() else 0
    risk_mae = (risk_preds[dark_mask] - risk_labels[dark_mask]).abs().mean().item() if dark_mask.any() else 0

    metrics = {**avg_losses, **dh_metrics}
    metrics["target_accuracy"] = tgt_acc
    metrics["intensity_accuracy"] = int_acc
    metrics["risk_mae"] = risk_mae
    return metrics


@torch.no_grad()
def _collect_dh_probs(model, loader, device):
    """Collect DH class-1 probabilities and labels from a loader."""
    import torch
    model.eval()
    all_probs, all_labels = [], []
    for batch in loader:
        batch_gpu = _batch_to_device(batch, device)
        outputs = model(batch_gpu)
        probs = torch.softmax(outputs["dark_humor_logits"], dim=-1)[:, 1]
        all_probs.append(probs.cpu())
        all_labels.append(batch["dark_humor"])
    return torch.cat(all_probs), torch.cat(all_labels)


@torch.no_grad()
def _threshold_sweep(model, loader, device, thresholds=None):
    """Sweep DH thresholds on a loader. Returns (best_thresh, best_f1%, results_list)."""
    import torch
    if thresholds is None:
        thresholds = np.arange(0.30, 0.71, 0.02)

    probs, labels = _collect_dh_probs(model, loader, device)
    best_f1, best_thresh = 0.0, 0.5
    results = []

    for thresh in thresholds:
        preds = (probs >= thresh).long()
        m = _compute_dh_metrics(preds, labels)
        results.append({
            "threshold": round(float(thresh), 2),
            "f1": round(m["dh_f1"], 2),
            "precision": round(m["dh_precision"], 2),
            "recall": round(m["dh_recall"], 2),
            "clean_recall": round(m["dh_clean_recall"], 2),
        })
        if m["dh_f1"] > best_f1:
            best_f1 = m["dh_f1"]
            best_thresh = float(thresh)

    return best_thresh, best_f1, results


@torch.no_grad()
def _evaluate_with_threshold(model, loader, device, threshold):
    """Evaluate with a custom DH threshold."""
    import torch
    probs, labels = _collect_dh_probs(model, loader, device)
    dh_preds = (probs >= threshold).long()
    m = _compute_dh_metrics(dh_preds, labels)
    m["threshold"] = threshold
    return m


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 3: V4 TRAINING — FULLY SELF-CONTAINED
# ═══════════════════════════════════════════════════════════════════════════════

def step_train_v4(v3_checkpoint_path):
    """
    Self-contained V4 training loop.
    Directly imports model/dataset/loss from the multimodal package
    and implements mixup + SWA + threshold sweep inline.
    Does NOT call train_multimodal.py or evaluate.py via subprocess.
    """
    banner("STEP 3: V4 FINE-TUNING (warm start + mixup + SWA)")

    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR
    import pandas as pd

    # Add project to path so multimodal.* imports work
    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))

    from multimodal.cached_dataset import create_cached_dataloaders
    from multimodal.models.fusion import MultimodalDarkHumorModel, MultiTaskLoss

    device = torch.device("cuda")
    cfg = V4

    RESULTS_DIR = PROJECT_DIR / "multimodal" / "results"
    CHECKPOINT_DIR = PROJECT_DIR / "multimodal" / "checkpoints"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Clean old checkpoints from previous runs
    for f in CHECKPOINT_DIR.glob("best_model.pt"):
        f.unlink()
    for f in CHECKPOINT_DIR.glob("checkpoint_epoch*.pt"):
        f.unlink()

    print(f"  Config:")
    print(f"    LR:          {cfg['lr']}")
    print(f"    Epochs:      {cfg['epochs']}")
    print(f"    Batch size:  {cfg['batch_size']}")
    print(f"    Mixup α:     {cfg['mixup_alpha']}")
    print(f"    SWA start:   epoch {cfg['swa_start']}")
    print(f"    Warm start:  {v3_checkpoint_path or 'None (from scratch)'}")
    print()

    # ── Data ─────────────────────────────────────────────────────────
    print("  [1/5] Loading cached dataloaders...")

    batch_size = cfg["batch_size"]
    loaders = None
    for attempt in range(1 + MAX_OOM_RETRIES):
        try:
            loaders = create_cached_dataloaders(
                batch_size=batch_size,
                num_workers=4,
                max_length=128,
            )
            break
        except Exception as e:
            if attempt < MAX_OOM_RETRIES:
                batch_size = max(32, batch_size // 2)
                print(f"    ⚠ Dataloader failed ({e}). Retrying with batch_size={batch_size}")
            else:
                raise

    print(f"    Train: {len(loaders['train'])} batches (bs={batch_size})")
    print(f"    Val:   {len(loaders['val'])} batches")
    print(f"    Test:  {len(loaders['test'])} batches")

    # ── Model ────────────────────────────────────────────────────────
    print("\n  [2/5] Building model...")
    model = MultimodalDarkHumorModel(
        vocab_size=50000,
        bilstm_embedding_dim=256,
        bilstm_hidden=512,
        bilstm_layers=3,
        bilstm_heads=4,
        fusion_hidden=1024,
        fusion_output=512,
        dropout=cfg["dropout"],
        device="cuda",
        use_cached_features=True,
        modality_dropout=cfg["modality_dropout"],
        use_aux_heads=True,
        branch_drop_probs=cfg["branch_drop_probs"],
    ).to(device)

    raw_model = model  # keep reference before DataParallel
    if torch.cuda.device_count() > 1:
        print(f"    Using {torch.cuda.device_count()} GPUs (DataParallel)")
        model = nn.DataParallel(model)

    counts = raw_model.param_count()
    print(f"    Trainable: {counts['total_trainable'] / 1e6:.2f}M params")

    # ── Warm start ───────────────────────────────────────────────────
    if v3_checkpoint_path and Path(v3_checkpoint_path).exists():
        print(f"\n    Loading V3 checkpoint for warm start...")
        ckpt = torch.load(v3_checkpoint_path, map_location=device, weights_only=True)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=False)
        old_f1 = ckpt.get("val_metrics", {}).get("dh_f1", 0)
        old_ep = ckpt.get("epoch", "?")
        print(f"    ✓ Loaded V3 epoch {old_ep} (val F1={old_f1:.1f}%)")
    else:
        print(f"\n    No V3 checkpoint available — training from scratch")

    # ── Loss setup ───────────────────────────────────────────────────
    print("\n  [3/5] Setting up loss + optimizer...")

    # Compute target-class weights from training CSV
    train_csv_candidates = [
        PROJECT_DIR / "data" / "final" / "final_train.csv",
        PROJECT_DIR / "data" / "processed" / "train.csv",
    ]
    train_csv = None
    for p in train_csv_candidates:
        if p.exists():
            train_csv = p
            break

    n_target_classes = 7
    target_weights = torch.ones(n_target_classes)
    if train_csv:
        train_df = pd.read_csv(train_csv)
        dark_mask_train = train_df["dark_humor"] == 1
        target_counts = train_df.loc[dark_mask_train, "target"].value_counts().sort_index()
        total_dark = dark_mask_train.sum()
        for cls_id in range(n_target_classes):
            count = target_counts.get(cls_id, 1)
            target_weights[cls_id] = total_dark / (n_target_classes * max(count, 1))
        target_weights = target_weights.clamp(max=10.0)
        print(f"    Target weights: {target_weights.tolist()}")
    else:
        print("    ⚠ Train CSV not found — using uniform target weights")

    target_weights = target_weights.to(device)

    criterion = MultiTaskLoss(
        task_weights={
            "dark_humor": cfg["w_dh"],
            "target": cfg["w_target"],
            "intensity": cfg["w_intensity"],
            "risk": cfg["w_risk"],
        },
        target_class_weights=target_weights,
        aux_weight=cfg["aux_weight"],
        focal_gamma=cfg["focal_gamma"],
        label_smoothing=cfg["label_smoothing"],
    ).to(device)

    # ── Optimizer + Scheduler ────────────────────────────────────────
    trainable_params = list(raw_model.trainable_parameters())
    optimizer = AdamW(
        trainable_params,
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        betas=(0.9, 0.999),
    )

    warmup_sched = LinearLR(optimizer, start_factor=0.01, total_iters=cfg["warmup_epochs"])
    main_sched = CosineAnnealingWarmRestarts(
        optimizer, T_0=cfg["T_0"], T_mult=2, eta_min=cfg["lr"] * 0.01,
    )
    scheduler = SequentialLR(
        optimizer, [warmup_sched, main_sched], milestones=[cfg["warmup_epochs"]],
    )

    # ═══════════════════════════════════════════════════════════════════
    #  TRAINING LOOP
    # ═══════════════════════════════════════════════════════════════════
    print(f"\n  [4/5] Training for {cfg['epochs']} epochs "
          f"(mixup={cfg['mixup_alpha']}, SWA@{cfg['swa_start']})...")
    print("-" * 70)

    history = {"train": [], "val": []}
    best_val_f1 = 0
    best_epoch = 0
    patience_counter = 0
    swa_state = {}
    swa_n = 0
    trainable_keys = [
        "bilstm", "fusion", "dark_humor", "target", "intensity", "risk"
    ]

    for epoch in range(1, cfg["epochs"] + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"\n  Epoch {epoch}/{cfg['epochs']} (lr={lr_now:.2e})")

        # ── Train one epoch ──────────────────────────────────────────
        model.train()
        running = {"total": 0, "dark_humor": 0, "target": 0,
                   "intensity": 0, "risk": 0, "aux_branches": 0}
        n_batches = 0
        correct_dh = 0
        total_dh = 0
        t0 = time.time()

        for i, batch in enumerate(loaders["train"]):
            batch_gpu = _batch_to_device(batch, device)
            labels = _labels_from_batch(batch, device)
            tier_weights = batch["tier_weight"].to(device)

            # ── Feature-space mixup ──────────────────────────────────
            mixup_alpha = cfg["mixup_alpha"]
            if mixup_alpha > 0:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                bsz = batch_gpu["clip_image_features"].size(0)
                idx = torch.randperm(bsz, device=device)

                # Mix only continuous features, NOT bilstm token ids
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

            optimizer.zero_grad()

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"    [!] NaN/Inf loss at batch {i+1} — skipping")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg["grad_clip"])
            optimizer.step()

            for k in running:
                running[k] += loss_dict.get(k, 0)
            n_batches += 1

            preds = outputs["dark_humor_logits"].argmax(dim=-1)
            correct_dh += (preds == labels["dark_humor"]).sum().item()
            total_dh += labels["dark_humor"].shape[0]

            if (i + 1) % 50 == 0:
                elapsed = time.time() - t0
                avg_loss = running["total"] / n_batches
                acc = correct_dh / total_dh * 100
                print(f"    [{i+1}/{len(loaders['train'])}] loss={avg_loss:.4f} "
                      f"dh_acc={acc:.1f}% ({elapsed:.0f}s)", flush=True)

        train_time = time.time() - t0

        if n_batches == 0:
            print("    ERROR: No batches processed!")
            continue

        train_metrics = {k: v / n_batches for k, v in running.items()}
        train_metrics["dh_accuracy"] = correct_dh / total_dh * 100
        train_metrics["epoch_time"] = train_time
        print(f"    TRAIN | loss={train_metrics['total']:.4f} "
              f"dh_acc={train_metrics['dh_accuracy']:.1f}% time={train_time:.0f}s")

        # ── Validate ─────────────────────────────────────────────────
        val_metrics = _evaluate_split(model, loaders["val"], criterion, device)
        print(f"    VAL   | loss={val_metrics['total']:.4f} "
              f"dh_f1={val_metrics['dh_f1']:.1f}% "
              f"clean_rec={val_metrics['dh_clean_recall']:.1f}% "
              f"tgt_acc={val_metrics['target_accuracy']:.1f}%")

        # ── Scheduler step ───────────────────────────────────────────
        scheduler.step()

        # ── SWA accumulation (from swa_start onward) ─────────────────
        if epoch >= cfg["swa_start"]:
            swa_n += 1
            for k, v in raw_model.state_dict().items():
                if any(k.startswith(p) for p in trainable_keys):
                    if k not in swa_state:
                        swa_state[k] = v.cpu().float().clone()
                    else:
                        swa_state[k] = (swa_state[k] * (swa_n - 1) + v.cpu().float()) / swa_n
            if swa_n == 1:
                print(f"    [SWA] Started accumulating (epoch {epoch})")
            elif swa_n % 5 == 0:
                print(f"    [SWA] {swa_n} checkpoints averaged")

        # Record history
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        # ── Best model tracking ──────────────────────────────────────
        val_f1 = val_metrics["dh_f1"]
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0

            # Save only trainable param state
            ckpt = {
                "epoch": epoch,
                "model_state_dict": {
                    k: v.cpu()
                    for k, v in raw_model.state_dict().items()
                    if any(k.startswith(p) for p in trainable_keys)
                },
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": cfg,
            }
            torch.save(ckpt, CHECKPOINT_DIR / "best_model.pt")
            print(f"    ★ New best! F1={val_f1:.1f}% → saved")
        else:
            patience_counter += 1
            print(f"    No improvement ({patience_counter}/{cfg['patience']})")
            if patience_counter >= cfg["patience"]:
                print(f"\n    Early stopping at epoch {epoch}!")
                break

        # Periodic checkpoint
        if epoch % cfg["save_every"] == 0:
            torch.save(
                {"epoch": epoch, "model_state_dict": raw_model.state_dict()},
                CHECKPOINT_DIR / f"checkpoint_epoch{epoch}.pt",
            )

    # ═══════════════════════════════════════════════════════════════════
    #  SWA: Apply averaged weights
    # ═══════════════════════════════════════════════════════════════════
    swa_improved = False
    if swa_n > 0:
        print(f"\n  Applying SWA ({swa_n} checkpoints from epoch {cfg['swa_start']})...")

        # Save current best state before SWA in case SWA hurts
        pre_swa_state = {k: v.clone() for k, v in raw_model.state_dict().items()}

        raw_model.load_state_dict(swa_state, strict=False)

        # Update BatchNorm running statistics
        print("  Updating BatchNorm statistics...")
        model.train()
        with torch.no_grad():
            for batch in loaders["train"]:
                batch_gpu = _batch_to_device(batch, device)
                model(batch_gpu)
        model.eval()

        swa_val = _evaluate_split(model, loaders["val"], criterion, device)
        swa_f1 = swa_val["dh_f1"]
        print(f"  SWA val F1: {swa_f1:.2f}% (vs best single epoch: {best_val_f1:.2f}%)")

        if swa_f1 >= best_val_f1:
            swa_improved = True
            print(f"  ★ SWA improved! Saving as best model.")
            best_val_f1 = swa_f1
            best_epoch = f"SWA({cfg['swa_start']}-{epoch})"
            ckpt = {
                "epoch": f"SWA-{swa_n}",
                "model_state_dict": {
                    k: v.cpu()
                    for k, v in raw_model.state_dict().items()
                    if any(k.startswith(p) for p in trainable_keys)
                },
                "val_metrics": swa_val,
                "config": cfg,
            }
            torch.save(ckpt, CHECKPOINT_DIR / "best_model.pt")
        else:
            print("  SWA did not improve. Reverting to best single-epoch weights.")
            raw_model.load_state_dict(pre_swa_state)

    # ═══════════════════════════════════════════════════════════════════
    #  TEST EVALUATION + THRESHOLD SWEEP
    # ═══════════════════════════════════════════════════════════════════
    print("\n  [5/5] Test evaluation...")

    # Load best checkpoint
    best_path = CHECKPOINT_DIR / "best_model.pt"
    if best_path.exists() and not swa_improved:
        # If SWA improved, model already holds SWA weights
        best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
        raw_model.load_state_dict(best_ckpt["model_state_dict"], strict=False)
    model.eval()

    test_metrics = _evaluate_split(model, loaders["test"], criterion, device)
    print(f"\n  TEST @ threshold=0.50:")
    print(f"    DH F1:         {test_metrics['dh_f1']:.2f}%")
    print(f"    DH Accuracy:   {test_metrics['dh_accuracy']:.2f}%")
    print(f"    DH Precision:  {test_metrics['dh_precision']:.2f}%")
    print(f"    DH Recall:     {test_metrics['dh_recall']:.2f}%")
    print(f"    Clean Recall:  {test_metrics['dh_clean_recall']:.2f}%")
    print(f"    Target Acc:    {test_metrics['target_accuracy']:.2f}%")
    print(f"    Intensity Acc: {test_metrics['intensity_accuracy']:.2f}%")
    print(f"    Risk MAE:      {test_metrics['risk_mae']:.4f}")

    # ── Threshold sweep on val ───────────────────────────────────────
    print("\n  Running threshold sweep on val set...")
    opt_thresh, opt_f1, sweep_data = _threshold_sweep(model, loaders["val"], device)
    print(f"  Optimal threshold: {opt_thresh:.2f} → val F1: {opt_f1:.1f}%")

    print(f"\n  {'Thresh':>8} {'F1':>7} {'Prec':>7} {'Rec':>7} {'CleanRec':>9}")
    print(f"  {'─' * 40}")
    for r in sweep_data:
        marker = " ★" if abs(r["threshold"] - opt_thresh) < 0.005 else ""
        print(f"  {r['threshold']:>8.2f} {r['f1']:>6.1f}% {r['precision']:>6.1f}% "
              f"{r['recall']:>6.1f}% {r['clean_recall']:>8.1f}%{marker}")

    # ── Re-evaluate test with optimal threshold ──────────────────────
    print(f"\n  Re-evaluating test @ threshold={opt_thresh:.2f}...")
    test_opt = _evaluate_with_threshold(model, loaders["test"], device, opt_thresh)
    print(f"  TEST @ threshold={opt_thresh:.2f}:")
    print(f"    DH F1:        {test_opt['dh_f1']:.2f}%")
    print(f"    DH Precision: {test_opt['dh_precision']:.2f}%")
    print(f"    DH Recall:    {test_opt['dh_recall']:.2f}%")
    print(f"    Clean Recall: {test_opt['dh_clean_recall']:.2f}%")

    # ── Comparison table ─────────────────────────────────────────────
    best_v4_f1 = max(test_metrics["dh_f1"], test_opt["dh_f1"])
    print(f"\n  ┌──────────────────────────────────────────────────┐")
    print(f"  │  RESULTS COMPARISON                              │")
    print(f"  │──────────────────────────────────────────────────│")
    print(f"  │  v1 (orig):    F1=65.55%  Clean=62.95%          │")
    print(f"  │  v2 (focal):   F1=65.75%  Clean=54.30%          │")
    print(f"  │  v3 (gentle):  F1=65.52%  Clean=58.13%          │")
    print(f"  │  v4 @0.50:     F1={test_metrics['dh_f1']:5.2f}%  "
          f"Clean={test_metrics['dh_clean_recall']:5.1f}%          │")
    print(f"  │  v4 @{opt_thresh:.2f}:     F1={test_opt['dh_f1']:5.2f}%  "
          f"Clean={test_opt['dh_clean_recall']:5.1f}%          │")
    d1 = best_v4_f1 - 65.55
    d3 = best_v4_f1 - 65.52
    print(f"  │──────────────────────────────────────────────────│")
    print(f"  │  vs v1: {'+'if d1>0 else ''}{d1:.2f}%  "
          f"vs v3: {'+'if d3>0 else ''}{d3:.2f}%              │")
    if best_v4_f1 > 65.52:
        print(f"  │  ★ V4 BEATS V3! Use this model.                 │")
    else:
        print(f"  │  V4 did not beat V3. Keep V3 model.             │")
    print(f"  └──────────────────────────────────────────────────┘")

    # ── Save results JSON ────────────────────────────────────────────
    results = {
        "best_epoch": str(best_epoch),
        "best_val_f1": best_val_f1,
        "swa_checkpoints": swa_n,
        "swa_improved": swa_improved,
        "optimal_threshold": opt_thresh,
        "optimal_threshold_val_f1": opt_f1,
        "test_metrics_default": {k: v for k, v in test_metrics.items()
                                 if isinstance(v, (int, float))},
        "test_metrics_optimized": test_opt,
        "threshold_sweep": sweep_data,
        "config": {k: v for k, v in cfg.items()},
        "history": {
            "train": [{k: (v if isinstance(v, (int, float)) else float(v))
                       for k, v in ep.items()} for ep in history["train"]],
            "val": [{k: (v if isinstance(v, (int, float)) else float(v))
                     for k, v in ep.items()} for ep in history["val"]],
        },
    }
    results_path = RESULTS_DIR / "training_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to {results_path}")

    print(f"\n  ✓ V4 TRAINING COMPLETE")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 4: COLLECT & DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════════

def step_collect():
    banner("STEP 4: COLLECTING RESULTS")

    output = WORK / "RESULTS"
    output.mkdir(exist_ok=True)

    targets = [
        ("multimodal/checkpoints/best_model.pt", "best_model.pt"),
        ("multimodal/results/training_results.json", "training_results.json"),
    ]

    # Also grab any other result files
    results_dir = PROJECT_DIR / "multimodal" / "results"
    if results_dir.exists():
        for f in results_dir.glob("*.json"):
            if f.name != "training_results.json":
                targets.append((f"multimodal/results/{f.name}", f.name))

    n = 0
    for src_rel, dst_name in targets:
        src = PROJECT_DIR / src_rel
        if src.exists():
            dst = output / dst_name
            shutil.copy2(src, dst)
            sz = dst.stat().st_size / (1024 * 1024)
            print(f"  {dst_name:40s} {sz:8.2f} MB")
            n += 1

    if n > 0:
        zip_out = WORK / "RESULTS.zip"
        with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in output.iterdir():
                z.write(f, f.name)
        print(f"\n  {n} files → {zip_out} ({zip_out.stat().st_size/1024/1024:.1f} MB)")
        print("  Download from: Output tab → RESULTS.zip")
        print("\n  Copy best_model.pt to:")
        print("    Dark-humor Project/final_project/RESULTS/best_model.pt")

    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()
    banner("V4 FINAL ATTEMPT — WARM START + MIXUP + SWA + THRESHOLD OPT")

    t0 = time.time()
    ok, v3_ckpt = step_setup()
    if not ok:
        print("\n  ✗ SETUP FAILED")
        sys.exit(1)
    print(f"  (setup: {(time.time()-t0)/60:.1f} min)\n")

    t0 = time.time()
    if not step_cache():
        print("\n  ✗ CACHING FAILED")
        sys.exit(1)
    print(f"  (cache: {(time.time()-t0)/60:.1f} min)\n")

    t0 = time.time()
    if not step_train_v4(v3_ckpt):
        print("\n  ✗ V4 TRAINING FAILED")
        sys.exit(1)
    print(f"  (train: {(time.time()-t0)/60:.1f} min)\n")

    step_collect()

    total = (time.time() - start) / 60
    banner("ALL DONE!")
    print(f"  Total: {total:.0f} minutes")
    print(f"  Download RESULTS.zip from Output tab")


if __name__ == "__main__":
    main()
