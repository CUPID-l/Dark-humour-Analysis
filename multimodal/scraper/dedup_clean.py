#!/usr/bin/env python3
"""
Deduplication & Quality Cleaning Script
========================================
Phase 0, Step 0.4 — Processes all downloaded datasets + D-Humor.

Operations:
  1. Quality filter: remove corrupt, tiny (<100x100), or oversized (>5MB) images
  2. Exact dedup: SHA256 hash → remove identical images
  3. Near dedup: perceptual hash (pHash) → remove visually similar images (hamming < 5)

Usage:
    python dedup_clean.py                  # Full run (quality + exact + near dedup)
    python dedup_clean.py --quality-only   # Only quality filtering
    python dedup_clean.py --exact-only     # Quality + exact dedup (skip near dedup)
    python dedup_clean.py --status         # Show current stats
    python dedup_clean.py --dry-run        # Preview what would be removed
"""

import os
import sys
import json
import hashlib
import argparse
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from PIL import Image
from tqdm import tqdm
import imagehash

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATASETS_DIR = PROJECT_ROOT / "data" / "raw_datasets"
D_HUMOR_DIR = PROJECT_ROOT.parent.parent / "D-Humor Dataset" / "Images"
REPORT_PATH = RAW_DATASETS_DIR / "dedup_report.json"
LOG_PATH = RAW_DATASETS_DIR / "dedup_clean.log"

# Quality thresholds
MIN_IMAGE_SIZE = (100, 100)   # pixels
MAX_FILE_SIZE_MB = 5
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

# Near-dedup threshold (hamming distance)
PHASH_THRESHOLD = 5  # images with hamming distance < 5 are considered near-duplicates

# Dataset image directories (relative to RAW_DATASETS_DIR unless absolute)
DATASET_IMAGE_DIRS = {
    "d_humor": {
        "paths": [str(D_HUMOR_DIR)],
        "priority": 1,  # highest priority — gold tier, never remove
        "tier": "gold",
    },
    "memotion": {
        "paths": ["memotion/memotion_dataset_7k/images"],
        "priority": 2,
        "tier": "silver",
    },
    "harmeme": {
        "paths": ["harmeme/mmf-master/data/datasets/memes/defaults/images"],
        "priority": 2,
        "tier": "silver",
    },
    "mmhs150k": {
        "paths": ["mmhs150k/img_resized"],
        "priority": 3,  # lowest priority — most expendable (150K images)
        "tier": "silver",
    },
    "propaganda_memes": {
        "paths": [
            "propaganda_memes/SEMEVAL-2021-task6-corpus-main/data/training_task3/training_set_task3",
            "propaganda_memes/SEMEVAL-2021-task6-corpus-main/data/dev_task3/dev_set_task3_labeled",
            "propaganda_memes/SEMEVAL-2021-task6-corpus-main/data/test_task3/test_set_task3",
        ],
        "priority": 2,
        "tier": "silver",
    },
    "tamil_troll": {
        "paths": [
            "tamil_troll/Tamil_troll_memes/train_images/uploaded_tamil_memes",
            "tamil_troll/Tamil_troll_memes/test_images/test_img",
        ],
        "priority": 2,
        "tier": "silver",
    },
}


# ============================================================
# LOGGING
# ============================================================

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


# ============================================================
# STEP 1: Discover all images
# ============================================================

def discover_images():
    """Find all images across all datasets. Returns list of dicts."""
    images = []
    
    for dataset_name, config in DATASET_IMAGE_DIRS.items():
        for rel_path in config["paths"]:
            # Handle absolute vs relative paths
            if os.path.isabs(rel_path):
                img_dir = Path(rel_path)
            else:
                img_dir = RAW_DATASETS_DIR / rel_path
            
            if not img_dir.exists():
                logging.warning(f"Directory not found: {img_dir} (dataset: {dataset_name})")
                continue
            
            for f in img_dir.iterdir():
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                    images.append({
                        "path": str(f),
                        "dataset": dataset_name,
                        "priority": config["priority"],
                        "tier": config["tier"],
                        "filename": f.name,
                    })
    
    return images


# ============================================================
# STEP 2: Quality filtering
# ============================================================

def quality_filter(images, dry_run=False):
    """Remove corrupt, too-small, or too-large images."""
    logging.info("=" * 60)
    logging.info("STEP 1: Quality Filtering")
    logging.info("=" * 60)
    
    passed = []
    removed = {
        "corrupt": [],
        "too_small": [],
        "too_large": [],
        "zero_bytes": [],
    }
    
    for img_info in tqdm(images, desc="Quality check", unit="img"):
        path = img_info["path"]
        
        # Check file size
        try:
            file_size = os.path.getsize(path)
        except OSError:
            removed["corrupt"].append(img_info)
            continue
        
        if file_size == 0:
            removed["zero_bytes"].append(img_info)
            continue
        
        if file_size > MAX_FILE_SIZE_MB * 1024 * 1024:
            removed["too_large"].append(img_info)
            continue
        
        # Check if image is valid and meets size requirements
        try:
            with Image.open(path) as im:
                im.verify()  # lightweight check
            # Re-open to get size (verify() invalidates the image object)
            with Image.open(path) as im:
                w, h = im.size
                if w < MIN_IMAGE_SIZE[0] or h < MIN_IMAGE_SIZE[1]:
                    removed["too_small"].append(img_info)
                    continue
        except Exception:
            removed["corrupt"].append(img_info)
            continue
        
        img_info["file_size"] = file_size
        passed.append(img_info)
    
    # Log results
    total_removed = sum(len(v) for v in removed.values())
    logging.info(f"Quality filter results:")
    logging.info(f"  Passed: {len(passed):,}")
    logging.info(f"  Removed: {total_removed:,}")
    logging.info(f"    - Corrupt/unreadable: {len(removed['corrupt']):,}")
    logging.info(f"    - Too small (<{MIN_IMAGE_SIZE}): {len(removed['too_small']):,}")
    logging.info(f"    - Too large (>{MAX_FILE_SIZE_MB}MB): {len(removed['too_large']):,}")
    logging.info(f"    - Zero bytes: {len(removed['zero_bytes']):,}")
    
    if not dry_run and total_removed > 0:
        # Delete removed files (but NEVER delete gold tier)
        deleted_count = 0
        for category, items in removed.items():
            for img_info in items:
                if img_info["tier"] == "gold":
                    logging.warning(f"  Skipping gold-tier removal: {img_info['path']}")
                    passed.append(img_info)  # keep it
                    continue
                try:
                    os.remove(img_info["path"])
                    deleted_count += 1
                except OSError as e:
                    logging.warning(f"  Could not delete {img_info['path']}: {e}")
        logging.info(f"  Deleted {deleted_count:,} files from disk")
    
    return passed, removed


# ============================================================
# STEP 3: Exact deduplication (SHA256)
# ============================================================

def exact_dedup(images, dry_run=False):
    """Remove exact duplicate images based on SHA256 hash."""
    logging.info("=" * 60)
    logging.info("STEP 2: Exact Deduplication (SHA256)")
    logging.info("=" * 60)
    
    hash_map = defaultdict(list)  # hash → [img_info, ...]
    
    for img_info in tqdm(images, desc="SHA256 hashing", unit="img"):
        try:
            sha = hashlib.sha256()
            with open(img_info["path"], "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha.update(chunk)
            img_info["sha256"] = sha.hexdigest()
            hash_map[img_info["sha256"]].append(img_info)
        except OSError:
            # File disappeared or became unreadable
            continue
    
    # For each group of duplicates, keep the highest priority (lowest number) image
    unique = []
    duplicates = []
    
    for hash_val, group in hash_map.items():
        if len(group) == 1:
            unique.append(group[0])
        else:
            # Sort by priority (1=gold, 2=silver-important, 3=silver-expendable)
            group.sort(key=lambda x: x["priority"])
            unique.append(group[0])  # keep the highest-priority one
            duplicates.extend(group[1:])
    
    logging.info(f"Exact dedup results:")
    logging.info(f"  Unique images: {len(unique):,}")
    logging.info(f"  Exact duplicates found: {len(duplicates):,}")
    
    # Show duplicate breakdown by dataset
    dup_by_dataset = defaultdict(int)
    for d in duplicates:
        dup_by_dataset[d["dataset"]] += 1
    for ds, count in sorted(dup_by_dataset.items(), key=lambda x: -x[1]):
        logging.info(f"    - {ds}: {count:,} duplicates removed")
    
    if not dry_run and duplicates:
        deleted_count = 0
        for img_info in duplicates:
            if img_info["tier"] == "gold":
                logging.warning(f"  Skipping gold-tier duplicate: {img_info['path']}")
                unique.append(img_info)
                continue
            try:
                os.remove(img_info["path"])
                deleted_count += 1
            except OSError:
                pass
        logging.info(f"  Deleted {deleted_count:,} duplicate files")
    
    return unique, duplicates


# ============================================================
# STEP 4: Near deduplication (pHash)
# ============================================================

def near_dedup(images, dry_run=False):
    """Remove near-duplicate images using perceptual hashing."""
    logging.info("=" * 60)
    logging.info("STEP 3: Near Deduplication (pHash, threshold={})".format(PHASH_THRESHOLD))
    logging.info("=" * 60)
    logging.info(f"  Computing perceptual hashes for {len(images):,} images...")
    
    # Compute perceptual hash for each image
    hashed_images = []
    hash_errors = 0
    
    for img_info in tqdm(images, desc="Perceptual hash", unit="img"):
        try:
            with Image.open(img_info["path"]) as im:
                img_info["phash"] = imagehash.phash(im)
                hashed_images.append(img_info)
        except Exception:
            hash_errors += 1
            # Keep the image if we can't hash it (don't lose data)
            hashed_images.append(img_info)
    
    if hash_errors > 0:
        logging.info(f"  Could not hash {hash_errors:,} images (kept anyway)")
    
    # For large datasets, use bucketing to avoid O(n²) comparisons
    # Group by the first 8 bits of the hash, then compare within groups
    logging.info(f"  Finding near-duplicates...")
    
    # Build hash buckets for approximate matching
    # We use a coarse hash (first 16 bits) to bucket, then fine-compare within buckets
    buckets = defaultdict(list)
    for img_info in hashed_images:
        if "phash" in img_info:
            # Use top bits as bucket key for approximate grouping
            coarse = str(img_info["phash"])[:4]  # first 4 hex chars = 16 bits
            buckets[coarse].append(img_info)
        else:
            buckets["_unhashed"].append(img_info)
    
    near_dups = set()  # indices of near-duplicates to remove
    img_index = {id(img): i for i, img in enumerate(hashed_images)}
    
    for bucket_key, bucket in tqdm(buckets.items(), desc="Comparing buckets", unit="bucket"):
        if bucket_key == "_unhashed" or len(bucket) < 2:
            continue
        
        # Compare all pairs within bucket
        for i in range(len(bucket)):
            if id(bucket[i]) in near_dups:
                continue
            for j in range(i + 1, len(bucket)):
                if id(bucket[j]) in near_dups:
                    continue
                if "phash" not in bucket[i] or "phash" not in bucket[j]:
                    continue
                
                dist = bucket[i]["phash"] - bucket[j]["phash"]
                if dist < PHASH_THRESHOLD:
                    # Keep the higher-priority one (lower priority number)
                    if bucket[i]["priority"] <= bucket[j]["priority"]:
                        near_dups.add(id(bucket[j]))
                    else:
                        near_dups.add(id(bucket[i]))
    
    unique = []
    duplicates = []
    for img_info in hashed_images:
        if id(img_info) in near_dups:
            duplicates.append(img_info)
        else:
            unique.append(img_info)
    
    logging.info(f"Near dedup results:")
    logging.info(f"  Unique images: {len(unique):,}")
    logging.info(f"  Near-duplicates found: {len(duplicates):,}")
    
    dup_by_dataset = defaultdict(int)
    for d in duplicates:
        dup_by_dataset[d["dataset"]] += 1
    for ds, count in sorted(dup_by_dataset.items(), key=lambda x: -x[1]):
        logging.info(f"    - {ds}: {count:,} near-duplicates removed")
    
    if not dry_run and duplicates:
        deleted_count = 0
        for img_info in duplicates:
            if img_info["tier"] == "gold":
                logging.warning(f"  Skipping gold-tier near-duplicate: {img_info['path']}")
                unique.append(img_info)
                continue
            try:
                os.remove(img_info["path"])
                deleted_count += 1
            except OSError:
                pass
        logging.info(f"  Deleted {deleted_count:,} near-duplicate files")
    
    return unique, duplicates


# ============================================================
# REPORT
# ============================================================

def save_report(report):
    """Save dedup report as JSON."""
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    logging.info(f"Report saved to {REPORT_PATH}")


def show_status():
    """Show current dataset status."""
    if REPORT_PATH.exists():
        with open(REPORT_PATH) as f:
            report = json.load(f)
        print(json.dumps(report, indent=2))
    else:
        print("No dedup report found. Run the script first.")
        # Just show image counts
        images = discover_images()
        by_dataset = defaultdict(int)
        for img in images:
            by_dataset[img["dataset"]] += 1
        print("\nCurrent image counts:")
        total = 0
        for ds, count in sorted(by_dataset.items()):
            print(f"  {ds:22s}: {count:>7,}")
            total += count
        print(f"  {'TOTAL':22s}: {total:>7,}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Dedup & quality cleaning for meme datasets")
    parser.add_argument("--quality-only", action="store_true", help="Only run quality filtering")
    parser.add_argument("--exact-only", action="store_true", help="Quality + exact dedup only")
    parser.add_argument("--status", action="store_true", help="Show current stats")
    parser.add_argument("--dry-run", action="store_true", help="Preview without deleting")
    args = parser.parse_args()
    
    setup_logging()
    
    if args.status:
        show_status()
        return
    
    logging.info("=" * 60)
    logging.info("🧹 DEDUP & QUALITY CLEANING")
    logging.info(f"   Started: {datetime.now().isoformat()}")
    logging.info(f"   Mode: {'DRY RUN' if args.dry_run else 'LIVE (will delete files)'}")
    logging.info("=" * 60)
    
    # Step 0: Discover
    logging.info("\nDiscovering images across all datasets...")
    all_images = discover_images()
    
    by_dataset = defaultdict(int)
    for img in all_images:
        by_dataset[img["dataset"]] += 1
    
    logging.info(f"Found {len(all_images):,} images across {len(by_dataset)} datasets:")
    for ds, count in sorted(by_dataset.items()):
        logging.info(f"  {ds:22s}: {count:>7,}")
    
    report = {
        "started_at": datetime.now().isoformat(),
        "initial_count": len(all_images),
        "initial_by_dataset": dict(by_dataset),
    }
    
    # Step 1: Quality filter
    clean_images, quality_removed = quality_filter(all_images, dry_run=args.dry_run)
    report["after_quality_filter"] = len(clean_images)
    report["quality_removed"] = {k: len(v) for k, v in quality_removed.items()}
    
    if args.quality_only:
        report["mode"] = "quality_only"
        save_report(report)
        return
    
    # Step 2: Exact dedup
    unique_images, exact_dups = exact_dedup(clean_images, dry_run=args.dry_run)
    report["after_exact_dedup"] = len(unique_images)
    report["exact_duplicates"] = len(exact_dups)
    
    if args.exact_only:
        report["mode"] = "exact_only"
        save_report(report)
        return
    
    # Step 3: Near dedup
    final_images, near_dups = near_dedup(unique_images, dry_run=args.dry_run)
    report["after_near_dedup"] = len(final_images)
    report["near_duplicates"] = len(near_dups)
    
    # Final summary
    final_by_dataset = defaultdict(int)
    for img in final_images:
        final_by_dataset[img["dataset"]] += 1
    
    report["final_count"] = len(final_images)
    report["final_by_dataset"] = dict(final_by_dataset)
    report["total_removed"] = report["initial_count"] - len(final_images)
    report["completed_at"] = datetime.now().isoformat()
    report["mode"] = "full" if not args.dry_run else "dry_run"
    
    logging.info("")
    logging.info("=" * 60)
    logging.info("📊 FINAL SUMMARY")
    logging.info("=" * 60)
    logging.info(f"  Initial images:      {report['initial_count']:>8,}")
    logging.info(f"  After quality filter: {report['after_quality_filter']:>8,}")
    logging.info(f"  After exact dedup:   {report['after_exact_dedup']:>8,}")
    logging.info(f"  After near dedup:    {report['after_near_dedup']:>8,}")
    logging.info(f"  Total removed:       {report['total_removed']:>8,}")
    logging.info(f"  Retention rate:      {len(final_images)/report['initial_count']*100:>7.1f}%")
    logging.info("")
    logging.info("Final counts by dataset:")
    for ds, count in sorted(final_by_dataset.items()):
        initial = report["initial_by_dataset"].get(ds, 0)
        removed = initial - count
        logging.info(f"  {ds:22s}: {count:>7,} (removed {removed:,})")
    
    save_report(report)
    logging.info("\n✅ Dedup & cleaning complete!")


if __name__ == "__main__":
    main()
