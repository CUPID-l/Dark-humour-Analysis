"""
Academic Dataset Downloader for Multimodal Dark Humor Detection
================================================================
Downloads all academic datasets listed in PROJECT_PLAN.md §5.3.
Stores raw files in data/raw_datasets/{dataset_name}/.

Usage:
    python download_datasets.py                  # Download all datasets
    python download_datasets.py --only hateful   # Download only Hateful Memes
    python download_datasets.py --status         # Show download status
    python download_datasets.py --skip-kaggle    # Skip datasets requiring Kaggle auth

Datasets:
    1. Hateful Memes (Facebook)    ~10K  - HuggingFace
    2. Memotion 2.0                ~10K  - Kaggle
    3. HarMeme (COVID)             ~3.5K - GitHub
    4. MMHS150K (Twitter subset)   ~15K  - Kaggle
    5. Propaganda Memes            ~950  - SemEval (GitHub)
    6. Tamil Troll Memes           ~2.5K - GitHub/HuggingFace

Note: FHM (Fine-grained Hateful Memes) requires Meta AI Research access request.
      It is listed but may need manual download.
"""

import os
import sys
import json
import shutil
import argparse
import hashlib
import zipfile
import tarfile
from pathlib import Path
from datetime import datetime

import requests
from tqdm import tqdm

# ============================================================================
# Configuration
# ============================================================================

# Project root (final_project/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "raw_datasets"

# State file for tracking downloads
STATE_FILE = DATA_ROOT / "download_state.json"

# Dataset definitions
DATASETS = {
    "hateful_memes": {
        "name": "Hateful Memes (Facebook AI)",
        "size": "~10K images",
        "source": "huggingface",
        "hf_dataset": "limjiayi/hateful_memes_expanded",
        "description": "Facebook's hateful memes challenge dataset with hateful/not-hateful labels and attack types.",
        "requires_auth": False,
    },
    "memotion": {
        "name": "Memotion Dataset 7K",
        "size": "~7K images",
        "source": "kaggle",
        "kaggle_dataset": "williamscott701/memotion-dataset-7k",
        "description": "Memes annotated with humor, sarcasm, offensiveness, and motivation.",
        "requires_auth": True,  # Kaggle API key needed
    },
    "harmeme": {
        "name": "HarMeme (Harmful Memes - COVID)",
        "size": "~3.5K images",
        "source": "github",
        "download_urls": [
            "https://github.com/di-dimitrov/mmf/archive/refs/heads/master.zip",
        ],
        "description": "COVID-19 harmful memes dataset with harmful/not labels and target categories. Images + annotations in di-dimitrov/mmf repo.",
        "requires_auth": False,
        "notes": "Data in: data/datasets/memes/defaults/images/ and data/datasets/memes/defaults/annotations/",
    },
    "mmhs150k": {
        "name": "MMHS150K (Multimodal Hate Speech)",
        "size": "~150K entries (~15K usable with images)",
        "source": "kaggle",
        "kaggle_dataset": "victorcallejasf/multimodal-hate-speech",
        "description": "Twitter multimodal hate speech dataset with hate categories (race, sex, religion, disability).",
        "requires_auth": True,
    },
    "propaganda_memes": {
        "name": "Propaganda Memes (SemEval 2021 Task 6)",
        "size": "~950 images",
        "source": "github",
        "download_urls": [
            "https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus/archive/refs/heads/main.zip",
        ],
        "description": "Memes annotated with propaganda techniques from SemEval 2021 Task 6.",
        "requires_auth": False,
    },
    "tamil_troll": {
        "name": "Tamil Troll Memes (DravidianLangTech)",
        "size": "~2.5K images",
        "source": "zenodo",
        "zenodo_url": "https://zenodo.org/records/4765573/files",
        "fallback_urls": [
            "https://github.com/bharathichezhiyan/TamilMemes/archive/refs/heads/master.zip",
        ],
        "description": "Tamil troll classification dataset (troll/not-troll). Data on Zenodo, code on GitHub.",
        "requires_auth": False,
    },
}


# ============================================================================
# State Management
# ============================================================================

def load_state():
    """Load download state from JSON file."""
    if STATE_FILE.exists():
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {
        "last_updated": None,
        "datasets": {key: {"status": "pending", "downloaded_at": None, "path": None, "error": None}
                     for key in DATASETS},
    }


def save_state(state):
    """Save download state to JSON file."""
    state["last_updated"] = datetime.now().isoformat()
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def print_status(state):
    """Print current download status."""
    print("\n" + "=" * 70)
    print("ACADEMIC DATASET DOWNLOAD STATUS")
    print("=" * 70)
    for key, ds in DATASETS.items():
        ds_state = state["datasets"].get(key, {"status": "pending"})
        status = ds_state["status"]
        icon = {"pending": "⏳", "downloading": "⬇️", "completed": "✅", "failed": "❌", "skipped": "⏭️"}
        print(f"  {icon.get(status, '?')} {ds['name']:<45} [{status}]")
        if ds_state.get("error"):
            print(f"      Error: {ds_state['error']}")
        if ds_state.get("path"):
            print(f"      Path: {ds_state['path']}")
    print("=" * 70)
    completed = sum(1 for d in state["datasets"].values() if d.get("status") == "completed")
    print(f"  Progress: {completed}/{len(DATASETS)} datasets downloaded")
    print()


# ============================================================================
# Download Helpers
# ============================================================================

def download_file(url, dest_path, desc=None):
    """Download a file with progress bar."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    desc = desc or dest_path.name

    with open(dest_path, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=desc, ncols=80
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

    return dest_path


def extract_zip(zip_path, extract_to):
    """Extract a zip file."""
    print(f"  Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print(f"  Extracted to {extract_to}")


def extract_tar(tar_path, extract_to):
    """Extract a tar/tar.gz file."""
    print(f"  Extracting {tar_path.name}...")
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(extract_to)
    print(f"  Extracted to {extract_to}")


# ============================================================================
# Dataset-Specific Downloaders
# ============================================================================

def download_hateful_memes(dest_dir):
    """Download Hateful Memes from HuggingFace datasets library."""
    print("  Using HuggingFace datasets library...")
    from datasets import load_dataset

    dest_dir.mkdir(parents=True, exist_ok=True)

    # Load the dataset — this version has text+labels (images may or may not be embedded)
    ds = load_dataset("limjiayi/hateful_memes_expanded")

    # Save each split
    total_with_images = 0
    total_samples = 0
    for split_name in ds:
        split_dir = dest_dir / split_name
        split_dir.mkdir(exist_ok=True)

        split_data = ds[split_name]
        print(f"  Processing {split_name} split: {len(split_data)} samples...")

        # Save metadata as JSONL
        metadata_path = dest_dir / f"{split_name}_metadata.jsonl"
        with open(metadata_path, "w", encoding="utf-8") as f:
            for i, item in enumerate(tqdm(split_data, desc=f"  {split_name}", ncols=80)):
                total_samples += 1
                # Save image if present and is a PIL Image
                item_meta = {}
                for k, v in item.items():
                    if k == "image" and v is not None:
                        try:
                            img_path = split_dir / f"{i:06d}.png"
                            v.save(str(img_path))
                            item_meta["image_path"] = str(img_path.relative_to(dest_dir))
                            total_with_images += 1
                        except Exception:
                            pass  # Image might be None or not a PIL Image
                    else:
                        item_meta[k] = v

                f.write(json.dumps(item_meta, default=str) + "\n")

    print(f"  Total samples: {total_samples}, with saved images: {total_with_images}")
    if total_with_images == 0:
        print("  ℹ️  No images embedded in this HF version — text+labels only (still useful for text pipeline)")

    print(f"  ✅ Hateful Memes saved to {dest_dir}")
    return True


def download_kaggle_dataset(kaggle_id, dest_dir):
    """Download a dataset from Kaggle."""
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Check for Kaggle credentials (supports token, env vars, or kaggle.json)
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_token = os.environ.get("KAGGLE_API_TOKEN")
    has_env = os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    if not kaggle_json.exists() and not has_env and not has_token:
        print("  ⚠️  Kaggle API credentials not found!")
        print(f"     Option 1: Place kaggle.json in {kaggle_json.parent}")
        print("     Option 2: Set KAGGLE_USERNAME and KAGGLE_KEY environment variables")
        print("     Option 3: Set KAGGLE_API_TOKEN environment variable")
        print("     Get your API key from: https://www.kaggle.com/settings → API → Create New Token")
        return False

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()

        print(f"  Downloading {kaggle_id} from Kaggle...")
        api.dataset_download_files(kaggle_id, path=str(dest_dir), unzip=True)
        print(f"  ✅ Downloaded to {dest_dir}")
        return True
    except Exception as e:
        print(f"  ❌ Kaggle download failed: {e}")
        return False


def download_github_dataset(urls, dest_dir):
    """Download dataset from GitHub (zip archives)."""
    dest_dir.mkdir(parents=True, exist_ok=True)

    for url in urls:
        filename = url.split("/")[-1]
        zip_path = dest_dir / filename

        print(f"  Downloading {filename}...")
        try:
            download_file(url, zip_path, desc=filename)

            if filename.endswith(".zip"):
                extract_zip(zip_path, dest_dir)
                zip_path.unlink()  # Remove zip after extraction
            elif filename.endswith((".tar.gz", ".tgz")):
                extract_tar(zip_path, dest_dir)
                zip_path.unlink()
        except requests.exceptions.HTTPError as e:
            print(f"  ❌ HTTP error downloading {url}: {e}")
            if zip_path.exists():
                zip_path.unlink()
            return False
        except Exception as e:
            print(f"  ❌ Failed to download {url}: {e}")
            return False

    print(f"  ✅ GitHub dataset saved to {dest_dir}")
    return True


def download_zenodo_dataset(zenodo_url, dest_dir, fallback_urls=None):
    """Download dataset from Zenodo (tries to find downloadable files)."""
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Zenodo API: get record files
    # Extract record ID from URL like https://zenodo.org/records/4765573/files
    import re
    record_match = re.search(r"records?/(\d+)", zenodo_url)
    if record_match:
        record_id = record_match.group(1)
        api_url = f"https://zenodo.org/api/records/{record_id}"

        print(f"  Fetching Zenodo record {record_id}...")
        try:
            resp = requests.get(api_url, timeout=30)
            resp.raise_for_status()
            record = resp.json()

            files = record.get("files", [])
            if not files:
                print("  ⚠️ No files found in Zenodo record")
            else:
                for f in files:
                    fname = f.get("key", "unknown")
                    furl = f.get("links", {}).get("self", "")
                    fsize = f.get("size", 0)
                    print(f"  Found: {fname} ({fsize / 1024 / 1024:.1f} MB)")

                    if furl:
                        file_path = dest_dir / fname
                        download_file(furl, file_path, desc=fname)

                        # Extract if archive
                        if fname.endswith(".zip"):
                            extract_zip(file_path, dest_dir)
                            file_path.unlink()
                        elif fname.endswith((".tar.gz", ".tgz")):
                            extract_tar(file_path, dest_dir)
                            file_path.unlink()

                print(f"  ✅ Zenodo dataset saved to {dest_dir}")
                return True
        except Exception as e:
            print(f"  ⚠️ Zenodo API failed: {e}")

    # Fallback to GitHub
    if fallback_urls:
        print("  Trying fallback URLs...")
        return download_github_dataset(fallback_urls, dest_dir)

    return False


# ============================================================================
# Main Download Orchestrator
# ============================================================================

def download_dataset(key, state):
    """Download a single dataset by key."""
    if key not in DATASETS:
        print(f"  ❌ Unknown dataset: {key}")
        return False

    ds = DATASETS[key]
    dest_dir = DATA_ROOT / key

    print(f"\n{'='*60}")
    print(f"📦 {ds['name']}")
    print(f"   Size: {ds['size']}")
    print(f"   Source: {ds['source']}")
    print(f"   Destination: {dest_dir}")
    print(f"{'='*60}")

    # Check if already completed
    ds_state = state["datasets"].get(key, {})
    if ds_state.get("status") == "completed" and dest_dir.exists():
        print(f"  ✅ Already downloaded. Skipping. (Use --force to re-download)")
        return True

    # Mark as downloading
    state["datasets"][key] = {"status": "downloading", "downloaded_at": None, "path": None, "error": None}
    save_state(state)

    success = False
    try:
        if ds["source"] == "huggingface":
            success = download_hateful_memes(dest_dir)
        elif ds["source"] == "kaggle":
            success = download_kaggle_dataset(ds["kaggle_dataset"], dest_dir)
        elif ds["source"] == "github":
            success = download_github_dataset(ds["download_urls"], dest_dir)
        elif ds["source"] == "zenodo":
            success = download_zenodo_dataset(
                ds.get("zenodo_url", ""),
                dest_dir,
                fallback_urls=ds.get("fallback_urls"),
            )
        else:
            print(f"  ❌ Unknown source type: {ds['source']}")
    except KeyboardInterrupt:
        print("\n\n  ⚠️ Download interrupted! State saved. Run again to resume.")
        state["datasets"][key]["status"] = "pending"
        state["datasets"][key]["error"] = "Interrupted by user"
        save_state(state)
        sys.exit(0)
    except Exception as e:
        print(f"  ❌ Error: {e}")
        state["datasets"][key]["status"] = "failed"
        state["datasets"][key]["error"] = str(e)
        save_state(state)
        return False

    if success:
        state["datasets"][key] = {
            "status": "completed",
            "downloaded_at": datetime.now().isoformat(),
            "path": str(dest_dir),
            "error": None,
        }
    else:
        state["datasets"][key]["status"] = "failed"
        if not state["datasets"][key].get("error"):
            state["datasets"][key]["error"] = "Download returned False"

    save_state(state)
    return success


def main():
    parser = argparse.ArgumentParser(
        description="Download academic datasets for multimodal dark humor detection."
    )
    parser.add_argument("--only", type=str, help="Download only this dataset (key name or partial match)")
    parser.add_argument("--status", action="store_true", help="Show download status and exit")
    parser.add_argument("--skip-kaggle", action="store_true", help="Skip datasets requiring Kaggle authentication")
    parser.add_argument("--force", action="store_true", help="Re-download even if already completed")
    args = parser.parse_args()

    # Ensure data directory exists
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    # Load state
    state = load_state()

    # Status-only mode
    if args.status:
        print_status(state)
        return

    # Determine which datasets to download
    if args.only:
        # Find matching dataset key
        matches = [k for k in DATASETS if args.only.lower() in k.lower() or args.only.lower() in DATASETS[k]["name"].lower()]
        if not matches:
            print(f"❌ No dataset matching '{args.only}'. Available: {', '.join(DATASETS.keys())}")
            return
        download_keys = matches
    else:
        download_keys = list(DATASETS.keys())

    # Force re-download
    if args.force:
        for key in download_keys:
            state["datasets"][key] = {"status": "pending", "downloaded_at": None, "path": None, "error": None}

    # Skip Kaggle if requested
    if args.skip_kaggle:
        for key in list(download_keys):
            if DATASETS[key].get("requires_auth") and DATASETS[key]["source"] == "kaggle":
                print(f"  ⏭️  Skipping {DATASETS[key]['name']} (requires Kaggle auth)")
                state["datasets"][key]["status"] = "skipped"
                state["datasets"][key]["error"] = "Skipped (--skip-kaggle flag)"
                download_keys.remove(key)
        save_state(state)

    print("\n" + "=" * 60)
    print("🚀 ACADEMIC DATASET DOWNLOADER")
    print(f"   Target directory: {DATA_ROOT}")
    print(f"   Datasets to download: {len(download_keys)}")
    print("=" * 60)

    # Download each dataset
    results = {}
    for key in download_keys:
        success = download_dataset(key, state)
        results[key] = success

    # Final status
    print_status(state)

    # Summary
    succeeded = sum(1 for v in results.values() if v)
    failed = sum(1 for v in results.values() if not v)
    print(f"\n📊 Summary: {succeeded} succeeded, {failed} failed out of {len(results)} attempted")

    if failed:
        print("\n💡 Tips for failed downloads:")
        print("   - Kaggle datasets need API credentials (kaggle.json)")
        print("   - Some datasets may require manual download due to access restrictions")
        print("   - Run with --status to see current state")
        print("   - Run again to retry failed downloads")


if __name__ == "__main__":
    main()
