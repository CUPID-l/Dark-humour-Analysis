#!/usr/bin/env python3
"""
ocr_extraction.py — Extract text from meme images using RapidOCR (ONNX Runtime).

Reads unified_labels.csv, runs OCR on images with empty ocr_text,
caches results to JSON, and updates the CSV.

Uses multiprocessing for speed on multi-core CPUs.

Usage:
    python ocr_extraction.py                      # OCR all images missing text
    python ocr_extraction.py --all                 # OCR ALL images (overwrite existing)
    python ocr_extraction.py --only d_humor        # OCR only one source
    python ocr_extraction.py --workers 4           # use 4 parallel workers
    python ocr_extraction.py --dry-run             # show what would be processed
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ─── CONFIG ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # final_project/
MAPPED_DIR = BASE_DIR / "data" / "mapped"
CACHE_DIR = BASE_DIR / "data" / "ocr_cache"
UNIFIED_CSV = MAPPED_DIR / "unified_labels.csv"

MAX_DIM = 800  # Resize images to this max dimension for faster OCR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def get_cache_key(image_path: str) -> str:
    """Generate a stable cache key from image path."""
    p = Path(image_path)
    return p.stem + "_" + str(abs(hash(str(p))))


def load_cache() -> dict:
    """Load existing OCR cache from disk."""
    cache_file = CACHE_DIR / "ocr_cache.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    """Save OCR cache to disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "ocr_cache.json"
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=None)


def ocr_single_image(image_path: str) -> str:
    """Run RapidOCR on a single image. Called in worker processes."""
    try:
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR()

        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        if max(w, h) > MAX_DIM:
            scale = MAX_DIM / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        arr = np.array(img)

        result, _ = engine(arr)
        if result:
            text = " ".join([line[1] for line in result]).strip()
        else:
            text = ""
        return text
    except Exception as e:
        return ""


def ocr_batch(image_paths: list) -> dict:
    """Run OCR on a batch of images in a single process (reuse engine)."""
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()
    results = {}
    for image_path in image_paths:
        try:
            img = Image.open(image_path).convert("RGB")
            w, h = img.size
            if max(w, h) > MAX_DIM:
                scale = MAX_DIM / max(w, h)
                img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            arr = np.array(img)
            result, _ = engine(arr)
            if result:
                text = " ".join([line[1] for line in result]).strip()
            else:
                text = ""
            results[image_path] = text
        except Exception:
            results[image_path] = ""
    return results


def main():
    parser = argparse.ArgumentParser(description="OCR extraction for meme images")
    parser.add_argument("--all", action="store_true",
                        help="OCR all images, not just those missing text")
    parser.add_argument("--only", type=str,
                        help="Only process this source dataset")
    parser.add_argument("--workers", type=int, default=3,
                        help="Number of parallel workers (default: 3)")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="Images per worker batch (default: 50)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be processed without running OCR")
    args = parser.parse_args()

    # Load unified dataset
    if not UNIFIED_CSV.exists():
        log.error(f"Unified labels not found: {UNIFIED_CSV}")
        log.error("Run label_mapping.py first!")
        sys.exit(1)

    df = pd.read_csv(UNIFIED_CSV)
    log.info(f"Loaded {len(df):,} samples from unified_labels.csv")

    # Determine which images need OCR
    if args.all:
        mask = pd.Series(True, index=df.index)
    else:
        mask = df["ocr_text"].isna() | (df["ocr_text"].astype(str).str.strip() == "")

    if args.only:
        mask = mask & (df["source"] == args.only)

    todo_df = df[mask].copy()
    log.info(f"Images to process: {len(todo_df):,}")

    if len(todo_df) == 0:
        log.info("Nothing to do!")
        return

    # Show breakdown
    log.info("Breakdown by source:")
    for src, count in todo_df.groupby("source").size().items():
        log.info(f"  {src:20s}: {count:,}")

    if args.dry_run:
        log.info("DRY RUN — exiting without processing")
        return

    # Load cache
    cache = load_cache()
    cache_hits = 0
    log.info(f"OCR cache: {len(cache):,} entries loaded")

    # Separate cached vs uncached
    to_ocr = []        # (df_index, image_path, cache_key)
    for idx, row in todo_df.iterrows():
        image_path = str(row["image_path"])
        cache_key = get_cache_key(image_path)
        if cache_key in cache:
            df.at[idx, "ocr_text"] = cache[cache_key]
            cache_hits += 1
        else:
            if os.path.exists(image_path):
                to_ocr.append((idx, image_path, cache_key))

    log.info(f"Cache hits: {cache_hits:,}, Need OCR: {len(to_ocr):,}")

    if not to_ocr:
        log.info("All images already cached!")
    else:
        # Split into batches for multiprocessing
        batch_size = args.batch_size
        batches = []
        for i in range(0, len(to_ocr), batch_size):
            batch_items = to_ocr[i:i + batch_size]
            batch_paths = [item[1] for item in batch_items]
            batches.append((i, batch_items, batch_paths))

        log.info(f"Processing {len(to_ocr):,} images in {len(batches)} batches "
                 f"with {args.workers} workers...")

        t0 = time.time()
        processed = 0
        errors = 0

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            # Submit all batches
            futures = {}
            for batch_idx, batch_items, batch_paths in batches:
                future = executor.submit(ocr_batch, batch_paths)
                futures[future] = (batch_idx, batch_items)

            # Collect results with progress bar
            pbar = tqdm(total=len(to_ocr), desc="OCR extraction", unit="img")
            for future in as_completed(futures):
                batch_idx, batch_items = futures[future]
                try:
                    results = future.result()
                    for df_idx, image_path, cache_key in batch_items:
                        text = results.get(image_path, "")
                        cache[cache_key] = text
                        df.at[df_idx, "ocr_text"] = text
                        processed += 1
                        pbar.update(1)
                except Exception as e:
                    log.warning(f"Batch {batch_idx} failed: {e}")
                    errors += len(batch_items)
                    pbar.update(len(batch_items))

                # Save cache periodically (every 5 batches)
                if processed % (batch_size * 5) < batch_size:
                    save_cache(cache)

            pbar.close()

        elapsed = time.time() - t0
        log.info("=" * 60)
        log.info("OCR EXTRACTION COMPLETE")
        log.info("=" * 60)
        log.info(f"Processed:   {processed:,}")
        log.info(f"Cache hits:  {cache_hits:,}")
        log.info(f"Errors:      {errors:,}")
        log.info(f"Time:        {elapsed/60:.1f} minutes "
                 f"({processed/max(elapsed,1):.1f} img/s)")
        log.info(f"Cache size:  {len(cache):,} entries")

    # Final cache save
    save_cache(cache)

    # Check text extraction quality
    new_text = df.loc[mask, "ocr_text"]
    has_text = new_text.notna() & (new_text.astype(str).str.strip() != "")
    log.info(f"Text found:  {has_text.sum():,} / {len(todo_df):,} "
             f"({100*has_text.mean():.1f}%)")

    # Save updated CSV
    log.info("Saving updated unified_labels.csv...")
    df.to_csv(UNIFIED_CSV, index=False)
    log.info(f"Saved: {UNIFIED_CSV}")

    # Also update per-split files
    for split_name in ("train", "val", "test"):
        split_df = df[df["split"] == split_name]
        out_split = MAPPED_DIR / f"labels_{split_name}.csv"
        split_df.to_csv(out_split, index=False)
    log.info("Updated per-split CSVs")

    # Summary
    total_has_text = df["ocr_text"].notna() & (df["ocr_text"].astype(str).str.strip() != "")
    log.info(f"\nOverall text coverage: {total_has_text.sum():,} / {len(df):,} "
             f"({100*total_has_text.mean():.1f}%)")


if __name__ == "__main__":
    main()
