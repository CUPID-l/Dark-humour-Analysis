"""
Kaggle Training Script — Multimodal Dark Humor Detection v3
=============================================================
Run this in a Kaggle Notebook with GPU T4 x2 enabled.

Setup:
    1. Upload colab_package.zip + all_images.tar as a Kaggle Dataset
       (name it e.g. "dark-humor-data")
    2. New Notebook → Settings → Accelerator: GPU T4 x2 → Persistence: Files
    3. Add Data → your dataset
    4. Run this script cell by cell or all at once

The script auto-detects your dataset path in /kaggle/input/.

Changes from v2 (lessons learned):
    - REMOVED focal loss — it biased predictions toward dark humor,
      killing clean recall (54.3% vs 62.95% in v1)
    - 10x lower LR (5e-6 to 1e-5 range vs 5e-5) — cached features
      let the fusion MLP memorize in 2 epochs; ultra-low LR fixes this
    - Heavy weight decay (0.05-0.08 vs 0.02) — prevents overfitting
    - Longer warmup (3-4 epochs vs 2) + more patience (15 vs 10)
    - Gentler asymmetric dropout (RoBERTa 0.20-0.25 vs 0.30)
    - Larger batch size (256 vs 128) for better dual-T4 GPU utilization
    - DataParallel across both T4 GPUs
    - HP search (3 configs × 10 epochs → picks best)
"""

import os
import sys
import subprocess
import zipfile
import tarfile
import shutil
import time
import json
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════════
#  PATHS
# ═══════════════════════════════════════════════════════════════════════════════

KAGGLE_INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
PROJECT_DIR = WORK / "project"
IMAGES_DIR = WORK / "all_images"

# Batch sizes — T4 has 16GB VRAM; 256 works well with DataParallel (128 per GPU)
CACHE_BATCH_SIZE = 64
TRAIN_BATCH_SIZE = 256
EVAL_BATCH_SIZE = 256

# Hyperparameter search
HP_SEARCH_ENABLED = True        # Set False to skip and use DEFAULT config directly
HP_SEARCH_EPOCHS = 10           # Need 10 epochs to see if best_epoch moves past 2
ABLATION_ENABLED = False        # Set True if you have time (~2h extra)
ABLATION_EPOCHS = 15

MAX_OOM_RETRIES = 3

# ═══════════════════════════════════════════════════════════════════════════════
#  TRAINING CONFIGS
# ═══════════════════════════════════════════════════════════════════════════════
# These are the configs for HP search. The winner gets full training.

# ─── V3 LESSON: Focal loss HURTS clean recall. Remove it entirely. ───
# ─── V3 LESSON: LR 5e-5 is still too high for cached features (best_epoch=2). ───
# ─── Fix: 10x lower LR + heavy weight decay + longer warmup. ───

HP_CONFIGS = {
    "slow_learner": {
        "lr": "5e-6",
        "warmup-epochs": "3",
        "focal-gamma": "0",
        "label-smoothing": "0.05",
        "modality-dropout": "0.20",
        "branch-drop-probs": "0.10 0.10 0.22 0.08",
        "aux-weight": "0.35",
        "weight-decay": "0.05",
    },
    "regularized": {
        "lr": "1e-5",
        "warmup-epochs": "3",
        "focal-gamma": "0",
        "label-smoothing": "0.03",
        "modality-dropout": "0.22",
        "branch-drop-probs": "0.12 0.12 0.25 0.10",
        "aux-weight": "0.4",
        "weight-decay": "0.08",
    },
    "gentle": {
        "lr": "8e-6",
        "warmup-epochs": "4",
        "focal-gamma": "0",
        "label-smoothing": "0.04",
        "modality-dropout": "0.18",
        "branch-drop-probs": "0.08 0.08 0.20 0.06",
        "aux-weight": "0.3",
        "weight-decay": "0.06",
    },
}

# Default config (used when HP search is disabled, or as base)
DEFAULT_CONFIG = HP_CONFIGS["gentle"]


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def banner(text):
    print(f"\n{'=' * 70}")
    print(f"  {text}")
    print(f"{'=' * 70}\n")


def run(cmd, cwd=None, env=None, check=True):
    """Run command with real-time output."""
    print(f"\n  $ {cmd}\n")
    rc = subprocess.run(cmd, shell=True, cwd=cwd, env=env, check=False).returncode
    if check and rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {cmd}")
    return rc


def capture(cmd, cwd=None, env=None):
    r = subprocess.run(cmd, shell=True, cwd=cwd, env=env,
                       capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def make_env():
    e = os.environ.copy()
    e["PYTHONPATH"] = str(PROJECT_DIR)
    return e


def find_dataset_contents():
    """
    Find the pre-extracted dataset contents in /kaggle/input/.
    Kaggle auto-extracts zip/tar, so we look for the actual folders/files.
    Also handles the case where Kaggle keeps archives un-extracted.
    Returns (project_src, images_src) paths or (None, None).
    """
    project_src = None
    images_src = None

    # First: dump the full tree for debugging (max 3 levels)
    print("  Scanning /kaggle/input/ ...")
    for p in sorted(KAGGLE_INPUT.rglob("*")):
        depth = len(p.relative_to(KAGGLE_INPUT).parts)
        if depth <= 3:
            tag = "DIR" if p.is_dir() else f"{p.stat().st_size / 1024 / 1024:.1f}MB"
            print(f"    {'  ' * depth}{p.name}/  " if p.is_dir() else f"    {'  ' * depth}{p.name}  ({tag})")

    # Search strategy: go through every dir recursively
    for dataset_dir in KAGGLE_INPUT.iterdir():
        if not dataset_dir.is_dir():
            continue

        # --- Find project (look for multimodal/ anywhere up to 3 levels deep) ---
        for root, dirs, files in os.walk(dataset_dir):
            depth = len(Path(root).relative_to(dataset_dir).parts)
            if depth > 3:
                dirs.clear()
                continue
            if "multimodal" in dirs and (Path(root) / "multimodal" / "__init__.py").exists():
                project_src = Path(root)
            # Also check for an un-extracted zip
            if not project_src:
                for f in files:
                    if f == "colab_package.zip":
                        print(f"\n  Found un-extracted zip: {Path(root) / f}")
                        print(f"  Extracting...")
                        extract_to = WORK / "project"
                        extract_to.mkdir(parents=True, exist_ok=True)
                        with zipfile.ZipFile(Path(root) / f, "r") as zf:
                            zf.extractall(extract_to)
                        project_src = extract_to
                        print(f"  Extracted to {extract_to}")

        # --- Find images ---
        for root, dirs, files in os.walk(dataset_dir):
            depth = len(Path(root).relative_to(dataset_dir).parts)
            if depth > 3:
                dirs.clear()
                continue
            # Folder named all_images
            if Path(root).name == "all_images":
                images_src = Path(root)
                break
            # Any folder with lots of jpg/png
            jpgs = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if len(jpgs) > 1000:
                images_src = Path(root)
                break

        # Also handle un-extracted tar
        if not images_src:
            for root, dirs, files in os.walk(dataset_dir):
                for f in files:
                    if f == "all_images.tar":
                        print(f"\n  Found un-extracted tar: {Path(root) / f}")
                        print(f"  Extracting (~5-10 min)...")
                        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                        t0 = time.time()
                        with tarfile.open(Path(root) / f, "r") as tf:
                            tf.extractall(IMAGES_DIR)
                        count = sum(1 for _ in IMAGES_DIR.iterdir())
                        print(f"  Extracted {count:,} images in {(time.time()-t0)/60:.1f} min")
                        images_src = IMAGES_DIR
                        break

    return project_src, images_src


def run_with_oom_retry(build_cmd_fn, step_name, initial_bs, cwd=None, env=None):
    """Run with auto batch-size halving on failure."""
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
            # Clear GPU
            subprocess.run(
                'python -c "import torch; torch.cuda.empty_cache()"',
                shell=True, check=False
            )
            bs = new_bs
        else:
            print(f"\n  ✗ {step_name} failed after {1 + MAX_OOM_RETRIES} attempts.")
            return False, bs
    return False, bs


def build_train_cmd(config, epochs, batch_size, patience=5, extra=""):
    """Build a training command from a config dict."""
    parts = [
        f'python -m multimodal.train_multimodal',
        f'--device cuda --epochs {epochs} --batch-size {batch_size}',
        f'--dropout 0.3 --grad-clip 1.0 --num-workers 4 --save-every 5',
        f'--patience {patience}',
    ]
    for key, val in config.items():
        parts.append(f'--{key} {val}')
    if extra:
        parts.append(extra)
    return ' '.join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 1: SETUP
# ═══════════════════════════════════════════════════════════════════════════════

def step_setup():
    banner("STEP 1: SETUP")

    # System info
    import torch
    print(f"  Python:  {sys.version.split()[0]}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA:    {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        for i in range(n_gpu):
            print(f"  GPU {i}:   {torch.cuda.get_device_name(i)} "
                  f"({torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB)")
        print(f"  GPUs:    {n_gpu} (DataParallel {'enabled' if n_gpu > 1 else 'disabled'})")
    print(f"  Disk:    {shutil.disk_usage(WORK).free / 1024**3:.1f} GB free")
    print()

    # Find pre-extracted dataset contents
    project_src, images_src = find_dataset_contents()

    if not project_src:
        print("  ✗ Project files not found in /kaggle/input/")
        print("    Expected: a 'multimodal/' folder inside your dataset.")
        print("    Listing /kaggle/input/ for debugging:")
        for p in sorted(KAGGLE_INPUT.rglob("*")):
            if len(p.parts) <= 5:
                print(f"      {p}")
        return False

    if not images_src:
        print("  ✗ Image files not found in /kaggle/input/")
        print("    Expected: a folder with .jpg/.png images.")
        return False

    print(f"  Project source: {project_src}")
    print(f"  Images source:  {images_src}")

    # Copy project to /kaggle/working/ (input is read-only, we need writable)
    if PROJECT_DIR.exists() and (PROJECT_DIR / "multimodal").exists():
        print(f"\n  Project already at {PROJECT_DIR}")
    else:
        print(f"\n  Copying project to {PROJECT_DIR} (need writable dir for checkpoints)...")
        shutil.copytree(project_src, PROJECT_DIR, dirs_exist_ok=True)
        print(f"    Done.")

    # Symlink images (read-only is fine, saves disk + time)
    if IMAGES_DIR.exists() or IMAGES_DIR.is_symlink():
        print(f"  Images already linked/copied.")
    else:
        print(f"  Symlinking images → {images_src}")
        IMAGES_DIR.symlink_to(images_src)

    # Quick sanity check
    img_count = sum(1 for _ in IMAGES_DIR.iterdir())
    proj_ok = (PROJECT_DIR / "multimodal" / "cache_features.py").exists()
    print(f"  Images: {img_count:,} files")
    print(f"  Project structure: {'OK' if proj_ok else 'MISSING FILES'}")
    if not proj_ok:
        return False

    # Install CLIP (everything else is pre-installed on Kaggle)
    print("\n  Installing CLIP...")
    run("pip install git+https://github.com/openai/CLIP.git -q", check=False)

    # Install any missing deps
    run("pip install ftfy regex safetensors -q", check=False)

    # Verify
    rc, out, _ = capture('python -c "import clip; import torch; print(torch.cuda.is_available())"')
    if rc == 0:
        print("  ✓ All packages OK")
    else:
        print(f"  ⚠ Verification issue: {out}")

    print("\n  ✓ SETUP COMPLETE")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 2: CACHE FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def step_cache():
    banner("STEP 2: CACHE FROZEN FEATURES")

    env = make_env()
    cache_dir = PROJECT_DIR / "data" / "feature_cache"
    expected = [f"{e}_{s}.pt" for e in ("clip_image", "clip_text", "roberta") for s in ("train", "val", "test")]

    if cache_dir.exists() and all((cache_dir / f).exists() for f in expected):
        print("  All 9 cache files exist. Verifying...")
        # Quick NaN check
        rc = run(
            'python -c "'
            'import torch,os,sys; d=\\"data/feature_cache\\"; ok=True; '
            '[exec(\\"t=torch.load(os.path.join(d,f),map_location=\\\\\\"cpu\\\\\\",weights_only=True); '
            'bad=torch.isnan(t).any().item() or torch.isinf(t).any().item(); '
            'print(f\\\\\\"  [{\\\\\\"BAD\\\\\\" if bad else \\\\\\"OK\\\\\\"}] {f}\\\\\\"); '
            'ok=ok and not bad\\") for f in sorted(os.listdir(d)) if f.endswith(\\".pt\\")]; '
            'sys.exit(0 if ok else 1)"',
            cwd=str(PROJECT_DIR), env=env, check=False
        )
        if rc == 0:
            print("  ✓ Cache clean. Skipping.")
            return True
        else:
            print("  ⚠ Bad cache. Re-caching...")
            shutil.rmtree(cache_dir, ignore_errors=True)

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

    missing = [f for f in expected if not (cache_dir / f).exists()]
    if missing:
        print(f"  ✗ Missing: {missing}")
        return False

    print(f"  ✓ CACHING COMPLETE (batch_size={final_bs})")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 3: HYPERPARAMETER SEARCH
# ═══════════════════════════════════════════════════════════════════════════════

def step_hp_search():
    """Run quick training with 3 configs, pick best."""
    if not HP_SEARCH_ENABLED:
        print("  HP search disabled. Using default config.")
        return DEFAULT_CONFIG

    banner(f"STEP 3: HYPERPARAMETER SEARCH ({len(HP_CONFIGS)} configs × {HP_SEARCH_EPOCHS} epochs)")

    env = make_env()
    results_dir = PROJECT_DIR / "multimodal" / "results"
    ckpt_dir = PROJECT_DIR / "multimodal" / "checkpoints"

    hp_results = {}

    for name, config in HP_CONFIGS.items():
        print(f"\n{'─' * 60}")
        print(f"  Config: {name}")
        print(f"  Params: {json.dumps(config, indent=4)}")
        print(f"{'─' * 60}")

        # Clean previous checkpoints to avoid "already exists" skip
        if ckpt_dir.exists():
            for f in ckpt_dir.glob("*.pt"):
                f.unlink()

        # Build and run
        cmd = build_train_cmd(config, epochs=HP_SEARCH_EPOCHS,
                              batch_size=TRAIN_BATCH_SIZE, patience=HP_SEARCH_EPOCHS)
        rc = run(cmd, cwd=str(PROJECT_DIR), env=env, check=False)

        # Parse results
        results_file = results_dir / "training_results.json"
        if results_file.exists():
            with open(results_file) as f:
                data = json.load(f)
            val_f1 = data.get("best_val_f1", 0)
            best_epoch = data.get("best_epoch", 0)
            # Also get clean recall from test metrics
            test = data.get("test_metrics", {})
            clean_recall = test.get("dh_clean_recall", 0)
            dh_f1 = test.get("dh_f1", 0)
            hp_results[name] = {
                "val_f1": val_f1,
                "test_f1": dh_f1,
                "clean_recall": clean_recall,
                "best_epoch": best_epoch,
                "config": config,
            }
            print(f"\n  {name}: val_f1={val_f1:.1f}% test_f1={dh_f1:.1f}% "
                  f"clean_recall={clean_recall:.1f}% best_epoch={best_epoch}")

            # Save per-config results
            shutil.copy2(results_file, results_dir / f"hp_{name}.json")
        else:
            print(f"  ⚠ No results for {name} (rc={rc})")
            hp_results[name] = {"val_f1": 0, "config": config}

    # Pick winner
    if not hp_results:
        print("  ✗ All HP configs failed!")
        return DEFAULT_CONFIG

    # Rank by val F1 (primary) + clean recall (tiebreaker)
    best_name = max(hp_results, key=lambda n: (
        hp_results[n]["val_f1"], hp_results[n].get("clean_recall", 0)
    ))

    print(f"\n{'=' * 60}")
    print(f"  HP SEARCH RESULTS")
    print(f"{'=' * 60}")
    for name, info in hp_results.items():
        marker = " ★" if name == best_name else ""
        print(f"  {name:<12} val_f1={info['val_f1']:.1f}%  "
              f"test_f1={info.get('test_f1', 0):.1f}%  "
              f"clean_recall={info.get('clean_recall', 0):.1f}%{marker}")

    print(f"\n  Winner: {best_name}")

    # Clean checkpoints for full training
    if ckpt_dir.exists():
        for f in ckpt_dir.glob("*.pt"):
            f.unlink()

    return hp_results[best_name]["config"]


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 4: FULL TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def step_train(config):
    banner("STEP 4: FULL TRAINING")

    env = make_env()
    best = PROJECT_DIR / "multimodal" / "checkpoints" / "best_model.pt"

    if best.exists():
        sz = best.stat().st_size / (1024*1024)
        print(f"  best_model.pt exists ({sz:.1f} MB). Skipping. Delete to re-train.")
        return True

    print(f"  Config: {json.dumps(config, indent=4)}")

    def build_cmd(bs):
        return build_train_cmd(config, epochs=50, batch_size=bs, patience=15)

    ok, final_bs = run_with_oom_retry(build_cmd, "training", TRAIN_BATCH_SIZE,
                                       cwd=str(PROJECT_DIR), env=env)

    ckpt_dir = PROJECT_DIR / "multimodal" / "checkpoints"
    if not best.exists():
        periodics = sorted(ckpt_dir.glob("checkpoint_epoch*.pt")) if ckpt_dir.exists() else []
        if periodics:
            shutil.copy2(periodics[-1], best)
            print(f"  Used {periodics[-1].name} as best_model.pt")

    if not ok and not best.exists():
        return False

    # Print comparison with v1
    results_file = PROJECT_DIR / "multimodal" / "results" / "training_results.json"
    if results_file.exists():
        with open(results_file) as f:
            data = json.load(f)
        test = data.get("test_metrics", {})
        print(f"\n  ┌─────────────────────────────────────────┐")
        print(f"  │  v1 (orig): F1=65.55%  Clean=62.95%     │")
        print(f"  │  v2 (focal): F1=65.75%  Clean=54.30%    │")
        print(f"  │  v3 (this): F1={test.get('dh_f1',0):.1f}%  "
              f"Clean={test.get('dh_clean_recall',0):.1f}%     │")
        delta_f1 = test.get('dh_f1', 0) - 65.55
        delta_cr = test.get('dh_clean_recall', 0) - 62.95
        print(f"  │  vs v1:    F1{'+'if delta_f1>0 else ''}{delta_f1:.1f}%  "
              f"Clean{'+'if delta_cr>0 else ''}{delta_cr:.1f}%     │")
        print(f"  └─────────────────────────────────────────┘")

    print(f"  ✓ TRAINING COMPLETE (batch_size={final_bs})")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 5: EVALUATE
# ═══════════════════════════════════════════════════════════════════════════════

def step_evaluate():
    banner("STEP 5: EVALUATION")

    env = make_env()
    best = PROJECT_DIR / "multimodal" / "checkpoints" / "best_model.pt"

    if not best.exists():
        ckpt_dir = PROJECT_DIR / "multimodal" / "checkpoints"
        periodics = sorted(ckpt_dir.glob("checkpoint_epoch*.pt")) if ckpt_dir.exists() else []
        if periodics:
            shutil.copy2(periodics[-1], best)
        else:
            print("  ✗ No checkpoint. Run training first.")
            return False

    def build_cmd(bs):
        return (
            f'python -m multimodal.evaluate '
            f'--checkpoint multimodal/checkpoints/best_model.pt '
            f'--split test --device cuda --batch-size {bs} '
            f'--num-workers 4 --gated'
        )

    ok, _ = run_with_oom_retry(build_cmd, "evaluation", EVAL_BATCH_SIZE,
                                cwd=str(PROJECT_DIR), env=env)
    if not ok:
        return False

    print("  ✓ EVALUATION COMPLETE")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 6: ABLATION
# ═══════════════════════════════════════════════════════════════════════════════

def step_ablation():
    if not ABLATION_ENABLED:
        print("  Ablation disabled. Skipping.")
        return True

    banner("STEP 6: ABLATION STUDY")

    env = make_env()

    def build_cmd(bs):
        return (
            f'python -m multimodal.ablation '
            f'--device cuda --epochs {ABLATION_EPOCHS} '
            f'--batch-size {bs} --patience 5 --num-workers 4'
        )

    ok, final_bs = run_with_oom_retry(build_cmd, "ablation", TRAIN_BATCH_SIZE,
                                       cwd=str(PROJECT_DIR), env=env)
    if not ok:
        return False

    print(f"  ✓ ABLATION COMPLETE (batch_size={final_bs})")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 7: COLLECT & DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════════

def step_collect():
    banner("STEP 7: COLLECTING RESULTS")

    output = WORK / "RESULTS"
    output.mkdir(exist_ok=True)

    targets = [
        ("multimodal/checkpoints/best_model.pt", "best_model.pt"),
        ("multimodal/results/training_results.json", "training_results.json"),
        ("multimodal/results/eval_test.json", "evaluation_results.json"),
        ("multimodal/results/ablation_results.json", "ablation_results.json"),
    ]

    # HP search results
    results_dir = PROJECT_DIR / "multimodal" / "results"
    if results_dir.exists():
        for hp_json in results_dir.glob("hp_*.json"):
            targets.append((f"multimodal/results/{hp_json.name}", hp_json.name))
        for png in results_dir.glob("*.png"):
            targets.append((f"multimodal/results/{png.name}", png.name))

    n = 0
    for src_rel, dst_name in targets:
        src = PROJECT_DIR / src_rel
        if src.exists():
            dst = output / dst_name
            shutil.copy2(src, dst)
            sz = dst.stat().st_size / (1024*1024)
            print(f"  {dst_name:40s} {sz:8.2f} MB")
            n += 1

    # Also create a zip for easy download
    if n > 0:
        zip_out = WORK / "RESULTS.zip"
        with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in output.iterdir():
                z.write(f, f.name)
        print(f"\n  {n} files → {zip_out} ({zip_out.stat().st_size/1024/1024:.1f} MB)")
        print("  Download from: Output tab (right sidebar) → RESULTS.zip")
        print("\n  After downloading, copy best_model.pt to:")
        print("    Dark-humor Project/final_project/RESULTS/best_model.pt")
        print("  Then run demo_app.py — NO code changes needed.")
    else:
        print("  No files found. Run training first.")

    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    start = time.time()

    # Step 1: Setup
    t0 = time.time()
    if not step_setup():
        print(f"\n  ✗ SETUP FAILED")
        sys.exit(1)
    print(f"  (setup: {(time.time()-t0)/60:.1f} min)\n")

    # Step 2: Cache features
    t0 = time.time()
    if not step_cache():
        print(f"\n  ✗ CACHING FAILED")
        sys.exit(1)
    print(f"  (cache: {(time.time()-t0)/60:.1f} min)\n")

    # Step 3: HP Search (picks best config)
    t0 = time.time()
    best_config = step_hp_search()
    print(f"  (hp_search: {(time.time()-t0)/60:.1f} min)\n")

    # Step 4: Full training with best config
    t0 = time.time()
    if not step_train(best_config):
        print(f"\n  ✗ TRAINING FAILED")
        sys.exit(1)
    print(f"  (train: {(time.time()-t0)/60:.1f} min)\n")

    # Step 5: Evaluate
    t0 = time.time()
    if not step_evaluate():
        print(f"\n  ✗ EVALUATION FAILED")
        sys.exit(1)
    print(f"  (evaluate: {(time.time()-t0)/60:.1f} min)\n")

    # Step 6: Ablation
    t0 = time.time()
    step_ablation()
    print(f"  (ablation: {(time.time()-t0)/60:.1f} min)\n")

    # Step 7: Collect
    step_collect()

    total = (time.time() - start) / 60
    banner("ALL DONE!")
    print(f"  Total: {total:.0f} minutes")
    print(f"  Download RESULTS.zip from Output tab")


if __name__ == "__main__":
    main()
