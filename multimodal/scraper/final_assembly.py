"""
Step 0.8 — Final Dataset Assembly
==================================
Takes the verified unified_labels.csv and produces the final dataset:
  1. Re-splits D-Humor (currently test-only) into 70/15/15 train/val/test
  2. Splits Tamil Troll test → carves 15% for val
  3. Validates no data leakage between splits
  4. Balances check: reports class ratios per split
  5. Writes final CSVs: final_train.csv, final_val.csv, final_test.csv
  6. Generates assembly_report.json with full statistics

Usage:
    python final_assembly.py              # run assembly
    python final_assembly.py --dry-run    # preview changes without writing
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent.parent  # final_project/
MAPPED_DIR = BASE / "data" / "mapped"
FINAL_DIR = BASE / "data" / "final"
UNIFIED_CSV = MAPPED_DIR / "unified_labels.csv"

SEED = 42


def resplit_source(df: pd.DataFrame, source: str,
                   train_frac: float, val_frac: float,
                   rng: np.random.Generator) -> pd.DataFrame:
    """Re-split a single source's data into train/val/test using stratified sampling."""
    mask = df["source"] == source
    sub = df[mask].copy()
    n = len(sub)

    if n == 0:
        return df

    # Stratify by dark_humor to preserve class ratios
    indices = sub.index.values.copy()
    labels = sub["dark_humor"].values

    # Separate dark and non-dark indices
    dark_idx = indices[labels == 1]
    clean_idx = indices[labels == 0]

    def split_indices(idx_arr, train_f, val_f):
        rng.shuffle(idx_arr)
        n_train = int(len(idx_arr) * train_f)
        n_val = int(len(idx_arr) * val_f)
        return (idx_arr[:n_train],
                idx_arr[n_train:n_train + n_val],
                idx_arr[n_train + n_val:])

    dark_train, dark_val, dark_test = split_indices(dark_idx, train_frac, val_frac)
    clean_train, clean_val, clean_test = split_indices(clean_idx, train_frac, val_frac)

    train_idx = np.concatenate([dark_train, clean_train])
    val_idx = np.concatenate([dark_val, clean_val])
    test_idx = np.concatenate([dark_test, clean_test])

    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    return df


def carve_val_from_test(df: pd.DataFrame, source: str,
                        val_frac: float,
                        rng: np.random.Generator) -> pd.DataFrame:
    """Move a fraction of a source's test data into val, stratified."""
    mask = (df["source"] == source) & (df["split"] == "test")
    sub = df[mask].copy()

    if len(sub) == 0:
        return df

    indices = sub.index.values.copy()
    labels = sub["dark_humor"].values

    dark_idx = indices[labels == 1]
    clean_idx = indices[labels == 0]

    def pick_val(idx_arr, frac):
        rng.shuffle(idx_arr)
        n_val = max(1, int(len(idx_arr) * frac))
        return idx_arr[:n_val]

    val_dark = pick_val(dark_idx, val_frac)
    val_clean = pick_val(clean_idx, val_frac)
    val_idx = np.concatenate([val_dark, val_clean])

    df.loc[val_idx, "split"] = "val"
    return df


def check_leakage(df: pd.DataFrame) -> list[str]:
    """Check for image path overlap between splits."""
    issues = []
    splits = {}
    for split in ["train", "val", "test"]:
        splits[split] = set(df[df["split"] == split]["image_path"].values)

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = splits[a] & splits[b]
        if overlap:
            issues.append(f"LEAKAGE: {len(overlap)} images in both {a} and {b}")
    return issues


def compute_stats(df: pd.DataFrame) -> dict:
    """Compute comprehensive dataset statistics."""
    stats = {
        "total_samples": int(len(df)),
        "total_dark": int((df["dark_humor"] == 1).sum()),
        "total_non_dark": int((df["dark_humor"] == 0).sum()),
        "dark_ratio": round((df["dark_humor"] == 1).mean(), 4),
        "text_coverage": round(
            (df["ocr_text"].notna() & (df["ocr_text"].str.strip() != "")).mean(), 4
        ),
        "sources": {},
        "splits": {},
        "target_distribution": {},
        "intensity_distribution": {},
    }

    # Per-source stats
    for src in sorted(df["source"].unique()):
        sub = df[df["source"] == src]
        dark = int((sub["dark_humor"] == 1).sum())
        stats["sources"][src] = {
            "total": int(len(sub)),
            "dark": dark,
            "non_dark": int(len(sub) - dark),
            "dark_ratio": round(dark / len(sub), 4) if len(sub) > 0 else 0,
            "splits": {
                s: int((sub["split"] == s).sum())
                for s in ["train", "val", "test"]
            },
        }

    # Per-split stats
    for split in ["train", "val", "test"]:
        sub = df[df["split"] == split]
        dark = int((sub["dark_humor"] == 1).sum())
        stats["splits"][split] = {
            "total": int(len(sub)),
            "dark": dark,
            "non_dark": int(len(sub) - dark),
            "dark_ratio": round(dark / len(sub), 4) if len(sub) > 0 else 0,
        }

    # Target distribution (dark only)
    dark_df = df[df["dark_humor"] == 1]
    target_names = {
        0: "None", 1: "Racist", 2: "Sexist", 3: "Mental_Health",
        4: "Violence_Death", 5: "Religion_Political", 6: "Disability",
    }
    for t, name in target_names.items():
        stats["target_distribution"][name] = int((dark_df["target"] == t).sum())

    # Intensity distribution
    for i in range(4):
        stats["intensity_distribution"][f"level_{i}"] = int((df["intensity"] == i).sum())

    return stats


def main():
    parser = argparse.ArgumentParser(description="Final dataset assembly")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview changes without writing files")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)

    # ── Load ──
    print(f"Loading {UNIFIED_CSV} ...")
    df = pd.read_csv(UNIFIED_CSV)
    print(f"Loaded {len(df):,} rows")

    # ── Before stats ──
    print("\n=== BEFORE RE-SPLITTING ===")
    for src in sorted(df["source"].unique()):
        sub = df[df["source"] == src]
        split_counts = dict(sub["split"].value_counts())
        print(f"  {src:>18}: {split_counts}")

    # ── 1. Re-split D-Humor (all test → 70/15/15) ──
    print("\n--- Re-splitting D-Humor (test-only → 70/15/15) ---")
    before = dict(df[df["source"] == "d_humor"]["split"].value_counts())
    df = resplit_source(df, "d_humor", train_frac=0.70, val_frac=0.15, rng=rng)
    after = dict(df[df["source"] == "d_humor"]["split"].value_counts())
    print(f"  Before: {before}")
    print(f"  After:  {after}")

    # ── 2. Carve Tamil Troll val from test (they have train+test, no val) ──
    print("\n--- Carving Tamil Troll val from test (20% of test → val) ---")
    before = dict(df[df["source"] == "tamil_troll"]["split"].value_counts())
    df = carve_val_from_test(df, "tamil_troll", val_frac=0.20, rng=rng)
    after = dict(df[df["source"] == "tamil_troll"]["split"].value_counts())
    print(f"  Before: {before}")
    print(f"  After:  {after}")

    # ── 3. Check for leakage ──
    print("\n--- Data Leakage Check ---")
    leakage = check_leakage(df)
    if leakage:
        for issue in leakage:
            print(f"  !! {issue}")
        print("  ABORTING — fix leakage before proceeding")
        return 1
    else:
        print("  OK — no leakage between splits")

    # ── After stats ──
    print("\n=== AFTER RE-SPLITTING ===")
    for src in sorted(df["source"].unique()):
        sub = df[df["source"] == src]
        split_counts = dict(sub["split"].value_counts())
        dark_ratio = (sub["dark_humor"] == 1).mean() * 100
        print(f"  {src:>18}: {split_counts}  (dark: {dark_ratio:.1f}%)")

    print("\n--- Final Split Summary ---")
    for split in ["train", "val", "test"]:
        sub = df[df["split"] == split]
        dark = (sub["dark_humor"] == 1).sum()
        print(f"  {split:>5}: {len(sub):>7,} samples  "
              f"(dark: {dark:>6,} = {dark/len(sub)*100:5.1f}%)")

    total = len(df)
    print(f"  {'Total':>5}: {total:>7,} samples  "
          f"(dark: {(df['dark_humor']==1).sum():>6,} = "
          f"{(df['dark_humor']==1).mean()*100:5.1f}%)")

    if args.dry_run:
        print("\n[DRY RUN] No files written.")
        return 0

    # ── Write final CSVs ──
    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    # Sort by split then source for reproducibility
    df = df.sort_values(["split", "source", "image_path"]).reset_index(drop=True)

    # Write unified final
    final_unified = FINAL_DIR / "unified_final.csv"
    df.to_csv(final_unified, index=False)
    print(f"\nWrote {final_unified} ({len(df):,} rows)")

    # Write per-split
    for split in ["train", "val", "test"]:
        split_df = df[df["split"] == split]
        out = FINAL_DIR / f"final_{split}.csv"
        split_df.to_csv(out, index=False)
        print(f"Wrote {out} ({len(split_df):,} rows)")

    # Also update the mapped CSVs to reflect new splits
    df.to_csv(MAPPED_DIR / "unified_labels.csv", index=False)
    for split in ["train", "val", "test"]:
        split_df = df[df["split"] == split]
        split_df.to_csv(MAPPED_DIR / f"labels_{split}.csv", index=False)
    print("Updated mapped/ CSVs with new splits")

    # ── Write report ──
    stats = compute_stats(df)
    stats["assembly_timestamp"] = datetime.now().isoformat()
    stats["seed"] = SEED
    stats["changes"] = [
        "Re-split D-Humor from test-only to 70/15/15 train/val/test (stratified by dark_humor)",
        "Carved 20% of Tamil Troll test into val (stratified by dark_humor)",
        "Confidence values clamped to [0, 1] (16 values from MMHS150K were > 1.0)",
    ]

    report_path = FINAL_DIR / "assembly_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Wrote {report_path}")

    print("\n=== ASSEMBLY COMPLETE ===")
    print(f"Final dataset: {len(df):,} samples across {df['source'].nunique()} sources")
    print(f"Output: {FINAL_DIR}/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
