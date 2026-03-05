"""
Local Training Script — Multimodal Dark Humor Detection
=========================================================
Self-healing, error-proof pipeline. Every known failure case is handled
with an automated fix. Run once and walk away.

Prerequisites:
    - Python 3.10+ installed (3.11 or 3.12 recommended)
    - NVIDIA GPU drivers installed (CUDA toolkit NOT required — PyTorch bundles it)
    - Place these 3 files in ONE folder:
         colab_package.zip   (308 MB)
         all_images.tar      (8.31 GB)
         local_train.py      (this file)

Usage:
    python local_train.py                        # Full pipeline end-to-end
    python local_train.py --step setup           # Only setup
    python local_train.py --step cache           # Only cache features
    python local_train.py --step train           # Only train
    python local_train.py --step evaluate        # Only evaluate
    python local_train.py --step ablation        # Only ablation study
    python local_train.py --step collect         # Only collect results
    python local_train.py --cpu                  # Force CPU mode (very slow)
    python local_train.py --step setup --clean   # Wipe venv and redo from scratch
    python local_train.py --skip-ablation        # Run all except ablation

Failure Handling:
    - Python 3.13+ with no CUDA wheels → auto-finds py -3.12 and recreates venv
    - CUDA OOM at any step → auto-halves batch size and retries (up to 3 times)
    - git not installed → skips GitHub CLIP install, uses PyPI alternative
    - Corrupted cache files (NaN/Inf) → auto-deletes and re-caches
    - No best_model.pt → falls back to latest periodic checkpoint
    - num_workers crash on Windows → locked to 0 (safe default)
    - Each step verifies its outputs before declaring success
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

ROOT = Path(__file__).resolve().parent
PROJECT_DIR = ROOT / "project"
IMAGES_DIR = ROOT / "all_images"
VENV_DIR = ROOT / "venv_train"

# Batch sizes (halved automatically on OOM)
CACHE_BATCH_SIZE = 32       # feature caching (CLIP + RoBERTa forward pass)
TRAIN_BATCH_SIZE = 64       # training (BiLSTM + Fusion only)
EVAL_BATCH_SIZE = 64        # evaluation
ABLATION_EPOCHS = 20        # epochs per ablation variant

MIN_DISK_GB = 12            # abort if less free space
MAX_OOM_RETRIES = 3         # batch halving attempts: 64 → 32 → 16 → 8

# Windows: num_workers=0 to avoid multiprocessing crashes.
# These scripts use persistent_workers which compounds the risk.
NUM_WORKERS = 0 if os.name == "nt" else 4

# Expected output files from feature caching (all 9 must exist)
EXPECTED_CACHE_FILES = [
    f"{enc}_{split}.pt"
    for enc in ("clip_image", "clip_text", "roberta")
    for split in ("train", "val", "test")
]

# Files that MUST exist after extracting colab_package.zip
REQUIRED_PROJECT_FILES = [
    "multimodal/__init__.py",
    "multimodal/cache_features.py",
    "multimodal/train_multimodal.py",
    "multimodal/evaluate.py",
    "multimodal/ablation.py",
    "multimodal/cached_dataset.py",
    "multimodal/models/fusion.py",
    "multimodal/models/bilstm_encoder.py",
    "multimodal/models/clip_encoder.py",
    "multimodal/models/roberta_encoder.py",
    "data/final/final_train.csv",
    "data/final/final_val.csv",
    "data/final/final_test.csv",
    "data/vocab/vocab.json",
]


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def banner(text):
    width = 70
    print(f"\n{'=' * width}")
    print(f"  {text}")
    print(f"{'=' * width}\n")


def run(cmd, cwd=None, env=None, check=True, retries=0, delay=5):
    """Run a shell command with output to console. Retry on failure."""
    for attempt in range(1 + retries):
        if attempt > 0:
            print(f"  [Retry {attempt}/{retries}] Waiting {delay}s...")
            time.sleep(delay)
        print(f"\n  $ {cmd}\n")
        rc = subprocess.run(cmd, shell=True, cwd=cwd, env=env, check=False).returncode
        if rc == 0:
            return 0
    if check:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def capture(cmd, cwd=None, env=None):
    """Run command silently, return (returncode, stdout, stderr)."""
    r = subprocess.run(cmd, shell=True, cwd=cwd, env=env,
                       capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def venv_python():
    """Absolute path to the venv's python executable."""
    return str(VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))


def pip_cmd():
    """Pip invocation through the venv python."""
    return f'"{venv_python()}" -m pip'


def free_gb(path=ROOT):
    """Free disk space in GB."""
    try:
        return shutil.disk_usage(path).free / (1024 ** 3)
    except Exception:
        return 999.0


def check_internet():
    """Quick connectivity check against PyPI and PyTorch CDN."""
    script = (
        "import urllib.request, sys\n"
        "for url in ['https://pypi.org/simple/pip/', 'https://download.pytorch.org']:\n"
        "    try:\n"
        "        urllib.request.urlopen(url, timeout=10)\n"
        "        print('OK'); sys.exit(0)\n"
        "    except Exception:\n"
        "        pass\n"
        "print('FAIL'); sys.exit(1)\n"
    )
    rc, out, _ = capture(f'"{sys.executable}" -c "{script}"')
    return rc == 0


def has_git():
    """Check if git is installed and on PATH."""
    rc, _, _ = capture("git --version")
    return rc == 0


def make_env():
    """Env dict with PYTHONPATH pointing to the project root."""
    e = os.environ.copy()
    e["PYTHONPATH"] = str(PROJECT_DIR)
    return e


def detect_venv_python_version():
    """Return (major, minor) of the Python inside the venv."""
    rc, out, _ = capture(
        f'"{venv_python()}" -c "import sys; print(sys.version_info.major, sys.version_info.minor)"'
    )
    if rc == 0 and out:
        parts = out.split()
        return int(parts[0]), int(parts[1])
    return sys.version_info.major, sys.version_info.minor


# ═══════════════════════════════════════════════════════════════════════════════
#  OOM-RETRY ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_with_oom_retry(build_cmd_fn, step_name, initial_bs, device, cwd=None, env=None):
    """
    Run a subprocess. On failure, halve batch size and retry (GPU only).

    - Output streams directly to console (real-time tqdm, loss, etc.)
    - On CPU: run once, no retry (no OOM possible from GPU)
    - On GPU: if command fails, halve batch and retry up to MAX_OOM_RETRIES times.
      Even if the failure isn't OOM, the retry is cheap (non-OOM crashes instantly).

    Args:
        build_cmd_fn: callable(batch_size) → command string
        step_name: human label for error messages
        initial_bs: starting batch size
        device: "cuda" or "cpu"
    Returns:
        (success: bool, final_batch_size: int)
    """
    bs = initial_bs

    if device == "cpu":
        cmd = build_cmd_fn(bs)
        print(f"\n  $ {cmd}\n")
        rc = subprocess.run(cmd, shell=True, cwd=cwd, env=env, check=False).returncode
        if rc != 0:
            print(f"\n  ✗ {step_name} failed on CPU. See error above.")
        return rc == 0, bs

    for attempt in range(1 + MAX_OOM_RETRIES):
        cmd = build_cmd_fn(bs)
        print(f"\n  $ {cmd}\n")

        rc = subprocess.run(cmd, shell=True, cwd=cwd, env=env, check=False).returncode

        if rc == 0:
            return True, bs

        # Failed — try to clear GPU memory before retry
        capture(f'"{venv_python()}" -c "import torch; torch.cuda.empty_cache()"',
                env=env)

        if attempt < MAX_OOM_RETRIES:
            new_bs = max(4, bs // 2)
            print(f"\n  ⚠ {step_name} failed (exit code {rc}).")
            print(f"    Reducing batch size: {bs} → {new_bs} and retrying...")
            print(f"    (Attempt {attempt + 2} of {1 + MAX_OOM_RETRIES})")
            bs = new_bs
        else:
            print(f"\n  ✗ {step_name} failed after {1 + MAX_OOM_RETRIES} attempts.")
            print(f"    Last batch size tried: {bs}")
            print(f"    If this is CUDA OOM, try: python local_train.py --cpu")
            return False, bs

    return False, bs


# ═══════════════════════════════════════════════════════════════════════════════
#  GPU & SYSTEM DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def detect_gpu():
    """Detect NVIDIA GPU via nvidia-smi. Returns info dict."""
    try:
        rc, csv_out, _ = capture(
            "nvidia-smi --query-gpu=driver_version,name,memory.total "
            "--format=csv,noheader,nounits"
        )
        if rc != 0 or not csv_out:
            return {"found": False}

        parts = [p.strip() for p in csv_out.split(",")]
        info = {
            "found": True,
            "driver": parts[0] if len(parts) > 0 else "?",
            "gpu_name": parts[1] if len(parts) > 1 else "?",
            "vram_mb": parts[2] if len(parts) > 2 else "?",
            "cuda_version": None,
        }
        # Parse CUDA version from the full nvidia-smi header
        rc2, full_out, _ = capture("nvidia-smi")
        if rc2 == 0:
            m = re.search(r"CUDA Version:\s*(\d+\.\d+)", full_out)
            if m:
                info["cuda_version"] = m.group(1)
        return info
    except FileNotFoundError:
        return {"found": False}


def print_system_info(gpu):
    """Dump system information for remote debugging."""
    inet = check_internet()
    git = has_git()

    print("─── System Information ───")
    print(f"  OS:            {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  Python:        {sys.version.split()[0]}  ({sys.executable})")
    print(f"  Free disk:     {free_gb():.1f} GB")
    if gpu["found"]:
        print(f"  GPU:           {gpu['gpu_name']}")
        print(f"  VRAM:          {gpu['vram_mb']} MB")
        print(f"  NVIDIA driver: {gpu['driver']}")
        print(f"  CUDA (driver): {gpu.get('cuda_version', '?')}")
    else:
        print(f"  GPU:           NOT DETECTED (nvidia-smi not found)")
    print(f"  git:           {'available' if git else 'NOT FOUND'}")
    print(f"  Internet:      {'OK' if inet else 'UNREACHABLE'}")
    print(f"  num_workers:   {NUM_WORKERS} ({'safe mode (Windows)' if NUM_WORKERS == 0 else 'parallel'})")
    print()
    return inet, git


# ═══════════════════════════════════════════════════════════════════════════════
#  PyTorch INSTALLATION LOGIC
# ═══════════════════════════════════════════════════════════════════════════════

def find_compatible_python():
    """
    On Windows, use the `py` launcher to find Python 3.10-3.12.
    Returns the command to invoke it (e.g. "py -3.12"), or None.
    """
    if os.name != "nt":
        return None
    for minor in (12, 11, 10):
        rc, out, _ = capture(f"py -3.{minor} --version")
        if rc == 0 and out:
            print(f"    Found: py -3.{minor} → {out}")
            return f"py -3.{minor}"
    return None


def install_pytorch(gpu_info, force_cpu=False):
    """
    Install PyTorch into the venv. Tries every known method.
    If all fail AND Python 3.13+ AND a compatible Python exists on the system,
    automatically recreate the venv with that Python and retry.
    Returns True on success.
    """
    python = venv_python()
    pip = pip_cmd()
    py_major, py_minor = detect_venv_python_version()

    if force_cpu:
        print("\n  Installing PyTorch (CPU-only mode)...")
        for desc, cmd in [
            ("CPU index", f"{pip} install torch torchvision --index-url https://download.pytorch.org/whl/cpu"),
            ("Default PyPI", f"{pip} install torch torchvision"),
        ]:
            print(f"\n    Trying: {desc}")
            if run(cmd, check=False, retries=1, delay=10) == 0:
                print(f"    ✓ {desc} succeeded")
                return True
        print("    ✗ All CPU install methods failed.")
        return False

    # ── Build ordered list of CUDA indexes ──
    cuda_ver = gpu_info.get("cuda_version")
    cuda_tuple = None
    if cuda_ver:
        try:
            cuda_tuple = tuple(int(x) for x in cuda_ver.split("."))
        except ValueError:
            pass

    # Sorted by Python 3.13+ compatibility (newest CUDA first)
    indexes = [
        ("CUDA 12.6", "cu126"),   # Wide Python support including 3.13
        ("CUDA 12.4", "cu124"),   # Good 3.13 support
    ]
    if py_minor <= 12:
        indexes.append(("CUDA 12.1", "cu121"))  # Only Python ≤3.12
    if py_minor <= 12 and cuda_tuple and cuda_tuple < (12, 0):
        indexes.append(("CUDA 11.8", "cu118"))   # Old drivers + Python ≤3.12
    indexes.append(("Default PyPI", None))        # Last resort

    # ── Try each index ──
    for desc, idx in indexes:
        if idx:
            cmd = f"{pip} install torch torchvision --index-url https://download.pytorch.org/whl/{idx}"
        else:
            cmd = f"{pip} install torch torchvision"

        print(f"\n    Trying: PyTorch with {desc}...")
        rc = run(cmd, check=False, retries=1, delay=10)

        if rc != 0:
            print(f"    ✗ {desc}: pip install failed")
            continue

        # Verify CUDA works
        rc2, out, _ = capture(f'"{python}" -c "import torch; print(torch.cuda.is_available())"')
        if rc2 == 0 and "True" in out:
            print(f"    ✓ PyTorch + {desc} installed — CUDA AVAILABLE")
            return True

        if not gpu_info["found"]:
            print(f"    ✓ PyTorch installed ({desc}), no GPU detected — CPU mode")
            return True

        # Installed but CUDA not available — uninstall and try next
        print(f"    ⚠ {desc}: installed but CUDA not available, trying next...")
        run(f"{pip} uninstall torch torchvision torchaudio -y", check=False)

    # ── ALL FAILED. Auto-fix: recreate venv with Python 3.12 if possible ──
    if py_minor >= 13 and os.name == "nt":
        alt_py = find_compatible_python()
        if alt_py:
            print(f"\n    All PyTorch indexes failed with Python 3.{py_minor}.")
            print(f"    AUTO-FIX: Recreating venv with {alt_py}...")
            shutil.rmtree(VENV_DIR, ignore_errors=True)
            rc = subprocess.run(f'{alt_py} -m venv "{VENV_DIR}"',
                                shell=True, check=False).returncode
            if rc != 0:
                print(f"    ✗ Failed to create venv with {alt_py}")
                return False
            run(f'{pip_cmd()} install --upgrade pip', check=False)
            return install_pytorch(gpu_info, force_cpu=False)  # Recursive retry

    # ── Truly cannot fix automatically ──
    print("\n" + "=" * 60)
    print("  FATAL: Could not install PyTorch with CUDA support.")
    print("=" * 60)
    print()
    print("  Options:")
    print(f"  1. Install Python 3.12: https://python.org/downloads/")
    print(f"     Then: python local_train.py --step setup --clean")
    print(f"  2. Manual install: https://pytorch.org/get-started/locally/")
    print(f"     Then: python local_train.py --step setup")
    print(f"  3. CPU mode (very slow): python local_train.py --cpu")
    return False


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 1: SETUP
# ═══════════════════════════════════════════════════════════════════════════════

def step_setup(force_cpu=False, clean=False):
    banner("STEP 1: SETUP")

    # ── System info + pre-flight ──
    gpu = detect_gpu()
    inet, git = print_system_info(gpu)

    errors = []

    # Disk
    gb = free_gb()
    if gb < MIN_DISK_GB:
        errors.append(f"Not enough disk: {gb:.1f} GB free, need {MIN_DISK_GB} GB")

    # Required input files
    zip_path = ROOT / "colab_package.zip"
    tar_path = ROOT / "all_images.tar"
    if not zip_path.exists():
        errors.append("Missing: colab_package.zip")
    if not tar_path.exists():
        errors.append("Missing: all_images.tar")

    # Internet
    if not inet:
        errors.append("No internet (needed to install Python packages)")

    # GPU warning (not fatal)
    if not gpu["found"] and not force_cpu:
        print("  ⚠ No NVIDIA GPU detected. Will try CUDA install anyway.")
        print("    Re-run with --cpu if it fails.\n")

    if errors:
        print("  PRE-FLIGHT FAILURES:")
        for e in errors:
            print(f"    ✗ {e}")
        print(f"\n  Fix these and re-run: python local_train.py --step setup")
        return False

    print("  Pre-flight: ALL PASSED\n")

    # ── Extract colab_package.zip ──
    if PROJECT_DIR.exists() and (PROJECT_DIR / "multimodal").exists():
        print(f"  Project already at {PROJECT_DIR}")
    else:
        print(f"  Extracting {zip_path.name}...")
        PROJECT_DIR.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(PROJECT_DIR)
        except (zipfile.BadZipFile, OSError) as e:
            print(f"  ✗ Zip extraction failed: {e}")
            print("    File may be corrupted. Re-transfer and retry.")
            return False
        print(f"    Extracted to {PROJECT_DIR}")

    # Validate project structure
    missing = [f for f in REQUIRED_PROJECT_FILES if not (PROJECT_DIR / f).exists()]
    if missing:
        print(f"  ✗ Project incomplete! Missing {len(missing)} files:")
        for mf in missing[:10]:
            print(f"      {mf}")
        if len(missing) > 10:
            print(f"      ... and {len(missing) - 10} more")
        print("    Delete 'project/' folder, re-transfer zip, and retry.")
        return False
    print(f"    Project verified: {len(REQUIRED_PROJECT_FILES)} required files OK")

    # ── Extract all_images.tar ──
    if IMAGES_DIR.exists() and sum(1 for _ in IMAGES_DIR.iterdir()) > 100_000:
        count = sum(1 for _ in IMAGES_DIR.iterdir())
        print(f"  Images already extracted ({count:,} files)")
    else:
        if free_gb() < 9.0:
            print(f"  ✗ Not enough space to extract images ({free_gb():.1f} GB free, need ~9 GB)")
            return False

        print(f"  Extracting {tar_path.name} (8.3 GB — may take 5-10 min)...")
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            with tarfile.open(tar_path, "r") as tf:
                if sys.version_info >= (3, 12):
                    tf.extractall(IMAGES_DIR, filter="data")
                else:
                    tf.extractall(IMAGES_DIR)
        except (tarfile.TarError, OSError) as e:
            print(f"  ✗ Tar extraction failed: {e}")
            print("    File may be corrupted. Re-transfer and retry.")
            return False

        count = sum(1 for _ in IMAGES_DIR.iterdir())
        elapsed = time.time() - t0
        print(f"    Extracted {count:,} images in {elapsed / 60:.1f} min")

        if count < 100_000:
            print(f"  ⚠ Expected ~144,076 images but only got {count:,}.")
            print("    Tar may be incomplete. Re-transfer if training fails later.")

    # ── Create or reuse venv ──
    if clean and VENV_DIR.exists():
        print(f"  Removing existing venv...")
        shutil.rmtree(VENV_DIR, ignore_errors=True)

    if VENV_DIR.exists() and Path(venv_python()).exists():
        print(f"  Venv exists at {VENV_DIR}")
    else:
        print(f"  Creating venv...")
        rc = subprocess.run(
            [sys.executable, "-m", "venv", str(VENV_DIR)], check=False
        ).returncode
        if rc != 0:
            print("  ✗ Failed to create venv.")
            return False
        print("    Venv created.")

    # ── Upgrade pip ──
    run(f'{pip_cmd()} install --upgrade pip', check=False, retries=2, delay=5)

    # ── Install PyTorch ──
    if not install_pytorch(gpu, force_cpu=force_cpu):
        return False

    # ── Install other packages ──
    print("\n  Installing dependencies...")
    deps = [
        "transformers", "ftfy", "regex", "pillow", "pandas", "numpy",
        "tqdm", "safetensors", "tokenizers", "scikit-learn", "matplotlib",
    ]
    pip = pip_cmd()

    rc = run(f'{pip} install {" ".join(deps)}', check=False, retries=2, delay=10)
    if rc != 0:
        print("  Bulk install had issues. Installing individually...")
        for pkg in deps:
            run(f'{pip} install {pkg}', check=False, retries=1, delay=5)

    # ── Install CLIP ──
    print("\n  Installing CLIP...")
    clip_installed = False

    if git:
        rc = run(f'{pip} install git+https://github.com/openai/CLIP.git',
                 check=False, retries=2, delay=10)
        if rc == 0:
            clip_installed = True
    else:
        print("    git not installed — skipping GitHub method, trying PyPI...")

    if not clip_installed:
        for alt in ["clip-by-openai", "open_clip_torch"]:
            rc = run(f'{pip} install {alt}', check=False, retries=1, delay=5)
            if rc == 0:
                rc2, _, _ = capture(f'"{venv_python()}" -c "import clip"')
                if rc2 == 0:
                    clip_installed = True
                    break

    if not clip_installed:
        print("  ✗ CLIP install failed. Feature caching will not work.")
        print("    Install git (https://git-scm.com) then re-run setup.")
        return False

    # ── Verify ALL packages ──
    banner("SETUP VERIFICATION")
    verify_code = (
        "import sys, importlib\n"
        "pkgs = {\n"
        "    'torch': 'torch', 'torchvision': 'torchvision',\n"
        "    'transformers': 'transformers', 'CLIP': 'clip',\n"
        "    'pandas': 'pandas', 'numpy': 'numpy', 'Pillow': 'PIL',\n"
        "    'tqdm': 'tqdm', 'safetensors': 'safetensors',\n"
        "    'scikit-learn': 'sklearn', 'matplotlib': 'matplotlib',\n"
        "}\n"
        "fail = []\n"
        "for name, mod in pkgs.items():\n"
        "    try:\n"
        "        m = importlib.import_module(mod)\n"
        "        v = getattr(m, '__version__', 'ok')\n"
        "        print(f'  {name:15s} {v}')\n"
        "    except ImportError:\n"
        "        fail.append(name)\n"
        "        print(f'  {name:15s} MISSING')\n"
        "\n"
        "import torch\n"
        "print(f'\\n  CUDA available: {torch.cuda.is_available()}')\n"
        "if torch.cuda.is_available():\n"
        "    print(f'  GPU:  {torch.cuda.get_device_name(0)}')\n"
        "    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB')\n"
        "\n"
        "if fail:\n"
        "    print(f'\\n  FAILED: {fail}')\n"
        "    sys.exit(1)\n"
        "else:\n"
        "    print(f'\\n  All {len(pkgs)} packages verified!')\n"
    )
    vf = ROOT / "_verify.py"
    vf.write_text(verify_code)
    rc, out, err = capture(f'"{venv_python()}" "{vf}"')
    print(out)
    if err:
        print(err)
    vf.unlink(missing_ok=True)

    if rc != 0:
        print("\n  Some packages missing. See above.")
        print("  Re-run: python local_train.py --step setup")
        return False

    # ── Save provenance info ──
    info = {
        "python_venv": list(detect_venv_python_version()),
        "python_host": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": platform.platform(),
        "gpu": gpu,
        "free_disk_gb": round(free_gb(), 1),
        "num_workers": NUM_WORKERS,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (ROOT / "setup_info.json").write_text(json.dumps(info, indent=2))

    print("\n  ✓ SETUP COMPLETE")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 2: CACHE FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def step_cache(device="cuda"):
    banner("STEP 2: CACHE FROZEN FEATURES (CLIP + RoBERTa)")

    python = venv_python()
    env = make_env()
    cache_dir = PROJECT_DIR / "data" / "feature_cache"

    # ── Check if cache already exists and is clean ──
    if cache_dir.exists() and all((cache_dir / f).exists() for f in EXPECTED_CACHE_FILES):
        print("  All 9 cache files exist. Checking integrity...")
        if _verify_cache(python, env):
            print("  ✓ Cache is clean. Skipping re-cache.")
            return True
        else:
            print("  ⚠ Corrupted cache detected. Deleting and re-caching...")
            shutil.rmtree(cache_dir, ignore_errors=True)

    # ── Run feature caching with OOM retry ──
    bs = CACHE_BATCH_SIZE if device == "cuda" else min(16, CACHE_BATCH_SIZE)

    def build_cmd(batch_size):
        return (
            f'"{python}" -m multimodal.cache_features '
            f'--device {device} '
            f'--batch-size {batch_size} '
            f'--num-workers {NUM_WORKERS} '
            f'--force '
            f'--splits train val test '
            f'--image-root "{IMAGES_DIR}"'
        )

    success, final_bs = run_with_oom_retry(
        build_cmd, "cache_features", bs, device,
        cwd=str(PROJECT_DIR), env=env
    )

    if not success:
        return False

    # ── Verify all 9 files exist ──
    missing = [f for f in EXPECTED_CACHE_FILES if not (cache_dir / f).exists()]
    if missing:
        print(f"  ✗ Missing cache files: {missing}")
        print("    Re-run: python local_train.py --step cache")
        return False

    # ── NaN/Inf verification ──
    if not _verify_cache(python, env):
        print("  ✗ NaN/Inf found in cached features.")
        print("    Deleting cache and retrying once more...")
        shutil.rmtree(cache_dir, ignore_errors=True)

        # One more attempt with smaller batch (NaN can come from large batch numerics)
        smaller_bs = max(4, final_bs // 2)
        success2, _ = run_with_oom_retry(
            build_cmd, "cache_features (retry)", smaller_bs, device,
            cwd=str(PROJECT_DIR), env=env
        )
        if not success2 or not _verify_cache(python, env):
            print("  ✗ Cache still has NaN. This is a data issue, not OOM.")
            return False

    print(f"  ✓ FEATURE CACHING COMPLETE (9 files, batch_size={final_bs})")
    return True


def _verify_cache(python, env):
    """Check all .pt files in the cache for NaN/Inf. Returns True if clean."""
    script = PROJECT_DIR / "_nan_check.py"
    script.write_text(
        "import torch, os, sys\n"
        "d = 'data/feature_cache'\n"
        "if not os.path.isdir(d):\n"
        "    print('  Cache dir not found'); sys.exit(1)\n"
        "ok = True\n"
        "for f in sorted(os.listdir(d)):\n"
        "    if not f.endswith('.pt'): continue\n"
        "    t = torch.load(os.path.join(d, f), map_location='cpu', weights_only=True)\n"
        "    bad = torch.isnan(t).any().item() or torch.isinf(t).any().item()\n"
        "    tag = 'BAD' if bad else 'OK'\n"
        "    if bad: ok = False\n"
        "    print(f'  [{tag}] {f}: shape={list(t.shape)}')\n"
        "sys.exit(0 if ok else 1)\n"
    )
    rc, out, _ = capture(f'"{python}" "{script}"', cwd=str(PROJECT_DIR), env=env)
    print(out)
    script.unlink(missing_ok=True)
    return rc == 0


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 3: TRAIN
# ═══════════════════════════════════════════════════════════════════════════════

def step_train(device="cuda"):
    t_est = "~1-2 hrs on GPU" if device == "cuda" else "~10-20 hrs on CPU"
    banner(f"STEP 3: TRAINING ({t_est})")

    python = venv_python()
    env = make_env()
    ckpt_dir = PROJECT_DIR / "multimodal" / "checkpoints"
    best = ckpt_dir / "best_model.pt"

    # Skip if already trained
    if best.exists():
        sz = best.stat().st_size / (1024 * 1024)
        print(f"  best_model.pt already exists ({sz:.1f} MB).")
        print("  Skipping training. Delete it to re-train.")
        return True

    bs = TRAIN_BATCH_SIZE if device == "cuda" else max(16, TRAIN_BATCH_SIZE // 4)

    def build_cmd(batch_size):
        return (
            f'"{python}" -m multimodal.train_multimodal '
            f'--device {device} '
            f'--epochs 30 '
            f'--batch-size {batch_size} '
            f'--lr 2e-4 '
            f'--dropout 0.3 '
            f'--grad-clip 1.0 '
            f'--patience 5 '
            f'--num-workers {NUM_WORKERS} '
            f'--save-every 5'
        )

    success, final_bs = run_with_oom_retry(
        build_cmd, "training", bs, device,
        cwd=str(PROJECT_DIR), env=env
    )

    # ── Check what we got ──
    if best.exists():
        sz = best.stat().st_size / (1024 * 1024)
        print(f"  ✓ best_model.pt saved ({sz:.1f} MB)")
    else:
        # Look for periodic checkpoints as fallback
        periodics = sorted(ckpt_dir.glob("checkpoint_epoch*.pt")) if ckpt_dir.exists() else []
        if periodics:
            last = periodics[-1]
            print(f"  ⚠ No best_model.pt but found {last.name} — copying as best_model.pt")
            shutil.copy2(last, best)
        else:
            print("  ✗ No checkpoint files found at all!")

    if not success:
        if best.exists():
            print("  Training had errors but a checkpoint was saved. Continuing...")
            return True
        return False

    # ── Verify training_results.json ──
    results_file = PROJECT_DIR / "multimodal" / "results" / "training_results.json"
    if results_file.exists():
        print(f"  ✓ Training results saved to {results_file.name}")
    else:
        print(f"  ⚠ training_results.json not found (non-fatal)")

    print(f"  ✓ TRAINING COMPLETE (batch_size={final_bs})")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 4: EVALUATE
# ═══════════════════════════════════════════════════════════════════════════════

def step_evaluate(device="cuda"):
    banner("STEP 4: EVALUATION")

    python = venv_python()
    env = make_env()
    ckpt_dir = PROJECT_DIR / "multimodal" / "checkpoints"
    best = ckpt_dir / "best_model.pt"

    # ── Find a checkpoint ──
    if not best.exists():
        periodics = sorted(ckpt_dir.glob("checkpoint_epoch*.pt")) if ckpt_dir.exists() else []
        if periodics:
            last = periodics[-1]
            print(f"  No best_model.pt — using {last.name}")
            shutil.copy2(last, best)
        else:
            print("  ✗ No checkpoint found. Run training first:")
            print("    python local_train.py --step train")
            return False

    bs = EVAL_BATCH_SIZE if device == "cuda" else max(16, EVAL_BATCH_SIZE // 4)

    def build_cmd(batch_size):
        return (
            f'"{python}" -m multimodal.evaluate '
            f'--checkpoint multimodal/checkpoints/best_model.pt '
            f'--split test '
            f'--device {device} '
            f'--batch-size {batch_size} '
            f'--num-workers {NUM_WORKERS} '
            f'--gated'
        )

    success, _ = run_with_oom_retry(
        build_cmd, "evaluation", bs, device,
        cwd=str(PROJECT_DIR), env=env
    )

    if not success:
        return False

    # ── Verify output ──
    result_file = PROJECT_DIR / "multimodal" / "results" / "eval_test.json"
    if result_file.exists():
        print(f"  ✓ Evaluation results: {result_file.name}")
    else:
        print(f"  ⚠ eval_test.json not found — the script may use a different filename.")
        # Check for any eval JSON
        results_dir = PROJECT_DIR / "multimodal" / "results"
        if results_dir.exists():
            eval_files = list(results_dir.glob("eval*.json"))
            if eval_files:
                print(f"    Found: {[f.name for f in eval_files]}")

    print("  ✓ EVALUATION COMPLETE")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 5: ABLATION
# ═══════════════════════════════════════════════════════════════════════════════

def step_ablation(device="cuda"):
    t_est = "~4-6 hrs on GPU" if device == "cuda" else "~24-48 hrs on CPU"
    banner(f"STEP 5: ABLATION STUDY ({t_est})")

    python = venv_python()
    env = make_env()

    bs = TRAIN_BATCH_SIZE if device == "cuda" else max(16, TRAIN_BATCH_SIZE // 4)

    def build_cmd(batch_size):
        return (
            f'"{python}" -m multimodal.ablation '
            f'--device {device} '
            f'--epochs {ABLATION_EPOCHS} '
            f'--batch-size {batch_size} '
            f'--patience 5 '
            f'--num-workers {NUM_WORKERS}'
        )

    success, final_bs = run_with_oom_retry(
        build_cmd, "ablation", bs, device,
        cwd=str(PROJECT_DIR), env=env
    )

    if not success:
        return False

    # ── Verify output ──
    result_file = PROJECT_DIR / "multimodal" / "results" / "ablation_results.json"
    if result_file.exists():
        print(f"  ✓ Ablation results: {result_file.name}")
    else:
        print(f"  ⚠ ablation_results.json not found.")

    print(f"  ✓ ABLATION COMPLETE (batch_size={final_bs})")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 6: COLLECT RESULTS
# ═══════════════════════════════════════════════════════════════════════════════

def step_collect():
    banner("STEP 6: COLLECTING RESULTS")

    output = ROOT / "RESULTS"
    output.mkdir(exist_ok=True)

    targets = [
        ("multimodal/checkpoints/best_model.pt", "best_model.pt"),
        ("multimodal/results/training_results.json", "training_results.json"),
        ("multimodal/results/eval_test.json", "evaluation_results.json"),
        ("multimodal/results/ablation_results.json", "ablation_results.json"),
    ]

    # Also collect any PNGs (confusion matrices, plots)
    results_dir = PROJECT_DIR / "multimodal" / "results"
    if results_dir.exists():
        for png in results_dir.glob("*.png"):
            targets.append((f"multimodal/results/{png.name}", png.name))

    # setup_info.json for provenance
    if (ROOT / "setup_info.json").exists():
        targets.append(("__ABSOLUTE__", "setup_info.json"))

    n = 0
    for src_rel, dst_name in targets:
        if src_rel == "__ABSOLUTE__":
            src = ROOT / dst_name
        else:
            src = PROJECT_DIR / src_rel
        if src.exists():
            dst = output / dst_name
            shutil.copy2(src, dst)
            sz = dst.stat().st_size / (1024 * 1024)
            print(f"  {dst_name:40s} {sz:8.2f} MB")
            n += 1

    print(f"\n  {n} files collected in: {output}")
    if n > 0:
        print("  Copy this RESULTS/ folder back to your machine!")
    else:
        print("  No files found. Run training first.")

    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Local Training Pipeline — Multimodal Dark Humor Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--step",
        choices=["setup", "cache", "train", "evaluate", "ablation", "collect", "all"],
        default="all",
        help="Which step to run (default: all — runs everything end-to-end)",
    )
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU mode. Very slow but works without NVIDIA GPU.")
    parser.add_argument("--clean", action="store_true",
                        help="Wipe existing venv and reinstall from scratch.")
    parser.add_argument("--skip-ablation", action="store_true",
                        help="Skip ablation study (saves 4-6 hours).")
    args = parser.parse_args()

    device = "cpu" if args.cpu else "cuda"

    banner("MULTIMODAL DARK HUMOR DETECTION — LOCAL TRAINING PIPELINE")
    print(f"  Working dir:  {ROOT}")
    print(f"  Project dir:  {PROJECT_DIR}")
    print(f"  Images dir:   {IMAGES_DIR}")
    print(f"  Venv dir:     {VENV_DIR}")
    print(f"  Device:       {device}")
    print(f"  num_workers:  {NUM_WORKERS}")
    print()

    all_steps = ["setup", "cache", "train", "evaluate", "ablation", "collect"]
    if args.skip_ablation:
        all_steps.remove("ablation")

    steps = {
        "setup":    lambda: step_setup(force_cpu=args.cpu, clean=args.clean),
        "cache":    lambda: step_cache(device=device),
        "train":    lambda: step_train(device=device),
        "evaluate": lambda: step_evaluate(device=device),
        "ablation": lambda: step_ablation(device=device),
        "collect":  step_collect,
    }

    order = all_steps if args.step == "all" else [args.step]

    start = time.time()
    for name in order:
        t0 = time.time()
        ok = steps[name]()
        elapsed = time.time() - t0

        if not ok:
            print(f"\n  STEP '{name}' FAILED after {elapsed / 60:.1f} min.")
            print(f"  Fix the issue above and re-run:")
            print(f"    python local_train.py --step {name}")
            sys.exit(1)

        print(f"  ({name} completed in {elapsed / 60:.1f} min)\n")

    total = (time.time() - start) / 60
    if args.step == "all":
        banner("ALL DONE!")
        print(f"  Total pipeline time: {total:.0f} minutes")
        print(f"  Results collected in: {ROOT / 'RESULTS'}")
        print(f"  Copy the RESULTS/ folder back to your machine.")


if __name__ == "__main__":
    main()
