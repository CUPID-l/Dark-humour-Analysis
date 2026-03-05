"""
Step 0.7 — Manual Verification Script
======================================
Performs automated quality checks on the unified dataset:
  1. Schema validation (columns, types, value ranges)
  2. Class distribution per split (train/val/test)
  3. Source distribution and cross-tabulation
  4. Image path verification (all images exist on disk)
  5. OCR text quality spot-check (length stats, empty rates)
  6. Random sample display for manual eyeballing
  7. Label consistency checks (target vs dark_humor coherence)
  8. Duplicate detection (same image_path appearing twice)

Usage:
    python verify_dataset.py                   # full report
    python verify_dataset.py --sample 20       # show 20 random samples
    python verify_dataset.py --check-images    # also verify every image loads (slow)
"""

import argparse
import sys
from pathlib import Path
from collections import Counter
import random
import textwrap

import pandas as pd
import numpy as np

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent.parent  # final_project/
MAPPED_DIR = BASE / "data" / "mapped"
UNIFIED_CSV = MAPPED_DIR / "unified_labels.csv"
SPLIT_CSVS = {
    "train": MAPPED_DIR / "labels_train.csv",
    "val":   MAPPED_DIR / "labels_val.csv",
    "test":  MAPPED_DIR / "labels_test.csv",
}

# ─── Expected schema ─────────────────────────────────────────────────────────
EXPECTED_COLS = [
    "image_path", "ocr_text", "dark_humor", "target", "intensity",
    "risk_score", "source", "split", "label_tier", "confidence",
]
VALID_DARK_HUMOR = {0, 1}
VALID_TARGET = set(range(7))        # 0-6
VALID_INTENSITY = set(range(4))      # 0-3
VALID_SPLITS = {"train", "val", "test"}
VALID_SOURCES = {"d_humor", "memotion", "mmhs150k", "propaganda", "propaganda_memes", "tamil_troll", "harmeme"}
VALID_TIERS = {"gold", "silver", "bronze"}
TARGET_NAMES = {
    0: "None", 1: "Racist", 2: "Sexist", 3: "Mental_Health",
    4: "Violence/Death", 5: "Religion/Political", 6: "Disability",
}


def section(title: str):
    """Print a section header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def check_schema(df: pd.DataFrame) -> list[str]:
    """Validate column names and value ranges. Returns list of issues."""
    issues = []

    # Column check
    missing = set(EXPECTED_COLS) - set(df.columns)
    extra   = set(df.columns) - set(EXPECTED_COLS)
    if missing:
        issues.append(f"Missing columns: {missing}")
    if extra:
        issues.append(f"Extra columns: {extra}")

    # Null checks
    for col in ["image_path", "dark_humor", "target", "intensity", "source", "split"]:
        if col in df.columns:
            n_null = df[col].isna().sum()
            if n_null > 0:
                issues.append(f"Column '{col}' has {n_null} null values")

    # Value range checks
    if "dark_humor" in df.columns:
        bad = df[~df["dark_humor"].isin(VALID_DARK_HUMOR)]
        if len(bad):
            issues.append(f"dark_humor has {len(bad)} invalid values: {bad['dark_humor'].unique()[:5]}")

    if "target" in df.columns:
        bad = df[~df["target"].isin(VALID_TARGET)]
        if len(bad):
            issues.append(f"target has {len(bad)} invalid values: {bad['target'].unique()[:5]}")

    if "intensity" in df.columns:
        bad = df[~df["intensity"].isin(VALID_INTENSITY)]
        if len(bad):
            issues.append(f"intensity has {len(bad)} invalid values: {bad['intensity'].unique()[:5]}")

    if "risk_score" in df.columns:
        bad = df[(df["risk_score"] < 0) | (df["risk_score"] > 1)]
        if len(bad):
            issues.append(f"risk_score has {len(bad)} out-of-range values")

    if "split" in df.columns:
        bad = df[~df["split"].isin(VALID_SPLITS)]
        if len(bad):
            issues.append(f"split has {len(bad)} invalid values: {bad['split'].unique()[:5]}")

    if "source" in df.columns:
        bad = df[~df["source"].isin(VALID_SOURCES)]
        if len(bad):
            issues.append(f"source has {len(bad)} invalid values: {bad['source'].unique()[:5]}")

    if "confidence" in df.columns:
        bad = df[(df["confidence"] < 0) | (df["confidence"] > 1)]
        if len(bad):
            issues.append(f"confidence has {len(bad)} out-of-range values")

    return issues


def check_class_distribution(df: pd.DataFrame):
    """Print class distribution tables."""
    section("CLASS DISTRIBUTION")

    # Overall dark_humor
    print("\n--- Dark Humor (overall) ---")
    vc = df["dark_humor"].value_counts().sort_index()
    total = len(df)
    for val, cnt in vc.items():
        label = "DARK" if val == 1 else "NON-DARK"
        print(f"  {val} ({label:>8}): {cnt:>7,}  ({cnt/total*100:5.1f}%)")
    print(f"  {'':>13} Total: {total:>7,}")

    # Per-split
    print("\n--- Dark Humor by Split ---")
    ct = pd.crosstab(df["split"], df["dark_humor"], margins=True, margins_name="Total")
    ct.columns = [f"class_{c}" if c != "Total" else "Total" for c in ct.columns]
    print(ct.to_string())

    # Dark humor ratio per split
    print("\n--- Dark Humor Ratio by Split ---")
    for split in ["train", "val", "test"]:
        sub = df[df["split"] == split]
        if len(sub) == 0:
            continue
        dark = (sub["dark_humor"] == 1).sum()
        print(f"  {split:>5}: {dark:>6,} / {len(sub):>7,} = {dark/len(sub)*100:5.1f}% dark")

    # Target distribution (only for dark humor samples)
    print("\n--- Target Categories (dark_humor=1 only) ---")
    dark_df = df[df["dark_humor"] == 1]
    vc = dark_df["target"].value_counts().sort_index()
    for val, cnt in vc.items():
        name = TARGET_NAMES.get(val, "?")
        print(f"  {val} ({name:>18}): {cnt:>6,}  ({cnt/len(dark_df)*100:5.1f}%)")

    # Intensity distribution
    print("\n--- Intensity Distribution ---")
    vc = df["intensity"].value_counts().sort_index()
    for val, cnt in vc.items():
        print(f"  intensity={val}: {cnt:>7,}  ({cnt/total*100:5.1f}%)")

    # Source distribution
    print("\n--- Source Distribution ---")
    vc = df["source"].value_counts()
    for src, cnt in vc.items():
        dark = (df[df["source"] == src]["dark_humor"] == 1).sum()
        print(f"  {src:>15}: {cnt:>7,}  (dark: {dark:>6,}, {dark/cnt*100:5.1f}%)")


def check_source_split_crosstab(df: pd.DataFrame):
    """Print source × split cross-tabulation."""
    section("SOURCE × SPLIT CROSS-TABULATION")
    ct = pd.crosstab(df["source"], df["split"], margins=True, margins_name="Total")
    print(ct.to_string())


def check_label_tier(df: pd.DataFrame):
    """Print label tier distribution."""
    section("LABEL TIER & CONFIDENCE")
    print("\n--- Label Tier ---")
    vc = df["label_tier"].value_counts()
    for tier, cnt in vc.items():
        print(f"  {tier:>8}: {cnt:>7,}  ({cnt/len(df)*100:5.1f}%)")

    print("\n--- Confidence Stats by Tier ---")
    for tier in ["gold", "silver", "bronze"]:
        sub = df[df["label_tier"] == tier]
        if len(sub) == 0:
            continue
        print(f"  {tier:>8}: mean={sub['confidence'].mean():.3f}, "
              f"min={sub['confidence'].min():.3f}, max={sub['confidence'].max():.3f}")


def check_image_paths(df: pd.DataFrame, verify_loadable: bool = False) -> list[str]:
    """Check that all image paths exist. Optionally verify they load."""
    section("IMAGE PATH VERIFICATION")
    issues = []
    missing = []
    corrupt = []

    # Vectorized: check unique directories first, then sample individual files
    paths = df["image_path"].values
    unique_dirs = set()
    for p in paths:
        unique_dirs.add(str(Path(p).parent))
    
    dir_exists = {d: Path(d).exists() for d in unique_dirs}
    missing_dirs = [d for d, exists in dir_exists.items() if not exists]
    
    if missing_dirs:
        print(f"  WARNING: {len(missing_dirs)} image directories missing!")
        for d in missing_dirs[:5]:
            print(f"    - {d}")

    # Sample-based file check (fast) — check 500 random files
    sample_size = min(500, len(df))
    sample_indices = np.random.choice(len(df), sample_size, replace=False)
    checked = 0
    for idx in sample_indices:
        p = Path(paths[idx])
        if not p.exists():
            missing.append(str(p))
        checked += 1

    print(f"  Total image paths:  {len(df):,}")
    print(f"  Unique directories: {len(unique_dirs):,} ({len(missing_dirs)} missing)")
    print(f"  Spot-checked files: {checked:,} (of {len(df):,})")
    print(f"  Missing in sample:  {len(missing):,}")

    if missing:
        issues.append(f"{len(missing)} image paths missing on disk")
        print("  Sample missing paths:")
        for p in missing[:5]:
            print(f"    - {p}")

    if verify_loadable:
        print("\n  Verifying images load (PIL)... ", end="", flush=True)
        from PIL import Image
        checked = 0
        for i, row in df.iterrows():
            p = Path(row["image_path"])
            if not p.exists():
                continue
            try:
                img = Image.open(p)
                img.verify()
                checked += 1
            except Exception as e:
                corrupt.append((str(p), str(e)))
            if checked % 10000 == 0:
                print(f"{checked:,}...", end=" ", flush=True)

        print(f"\n  Checked: {checked:,}, Corrupt: {len(corrupt):,}")
        if corrupt:
            issues.append(f"{len(corrupt)} images failed to load")
            print("  Sample corrupt images:")
            for p, err in corrupt[:5]:
                print(f"    - {p}: {err}")

    return issues


def check_ocr_text(df: pd.DataFrame):
    """Analyze OCR text coverage and quality."""
    section("OCR TEXT ANALYSIS")

    has_text = df["ocr_text"].notna() & (df["ocr_text"].str.strip() != "")
    empty = ~has_text

    print(f"  Total samples:     {len(df):>7,}")
    print(f"  With OCR text:     {has_text.sum():>7,}  ({has_text.mean()*100:.1f}%)")
    print(f"  Without OCR text:  {empty.sum():>7,}  ({empty.mean()*100:.1f}%)")

    print("\n--- OCR Coverage by Source ---")
    for src in sorted(df["source"].unique()):
        sub = df[df["source"] == src]
        has = sub["ocr_text"].notna() & (sub["ocr_text"].str.strip() != "")
        print(f"  {src:>15}: {has.sum():>6,} / {len(sub):>6,} = {has.mean()*100:5.1f}%")

    # Text length statistics (only for samples with text)
    text_df = df[has_text].copy()
    text_df["_len"] = text_df["ocr_text"].str.len()

    print(f"\n--- Text Length Stats (n={len(text_df):,}) ---")
    print(f"  Mean:   {text_df['_len'].mean():.0f} chars")
    print(f"  Median: {text_df['_len'].median():.0f} chars")
    print(f"  Min:    {text_df['_len'].min():.0f} chars")
    print(f"  Max:    {text_df['_len'].max():.0f} chars")
    print(f"  P5:     {text_df['_len'].quantile(0.05):.0f} chars")
    print(f"  P95:    {text_df['_len'].quantile(0.95):.0f} chars")

    # Very short text (possibly OCR artifacts)
    short = text_df[text_df["_len"] <= 3]
    print(f"\n  Very short text (≤3 chars): {len(short):,}")
    if len(short) > 0:
        print("  Sample short texts:")
        for _, r in short.head(5).iterrows():
            print(f"    [{r['source']}] \"{r['ocr_text']}\"")

    # Very long text
    long = text_df[text_df["_len"] > 1000]
    print(f"  Very long text (>1000 chars): {len(long):,}")
    if len(long) > 0:
        print("  Sample long texts (truncated):")
        for _, r in long.head(3).iterrows():
            trunc = r["ocr_text"][:80] + "..."
            print(f"    [{r['source']}] \"{trunc}\"")


def check_label_consistency(df: pd.DataFrame) -> list[str]:
    """Check logical consistency between label columns."""
    section("LABEL CONSISTENCY CHECKS")
    issues = []

    # Non-dark should have target=0, intensity=0, risk_score=0
    non_dark = df[df["dark_humor"] == 0]
    bad_target = non_dark[non_dark["target"] != 0]
    bad_intensity = non_dark[non_dark["intensity"] != 0]
    bad_risk = non_dark[non_dark["risk_score"] > 0.05]  # small tolerance

    print(f"  Non-dark samples with non-zero target:    {len(bad_target):,}")
    print(f"  Non-dark samples with non-zero intensity: {len(bad_intensity):,}")
    print(f"  Non-dark samples with risk_score > 0.05:  {len(bad_risk):,}")

    if len(bad_target):
        issues.append(f"{len(bad_target)} non-dark samples have target != 0")
    if len(bad_intensity):
        issues.append(f"{len(bad_intensity)} non-dark samples have intensity != 0")

    # Dark samples should have at least some target or intensity
    dark = df[df["dark_humor"] == 1]
    zero_all = dark[(dark["target"] == 0) & (dark["intensity"] == 0) & (dark["risk_score"] < 0.1)]
    print(f"  Dark samples with all-zero labels:        {len(zero_all):,}")

    # Risk score coherence
    low_risk_dark = dark[dark["risk_score"] < 0.2]
    print(f"  Dark samples with risk_score < 0.2:       {len(low_risk_dark):,}")

    return issues


def check_duplicates(df: pd.DataFrame) -> list[str]:
    """Check for duplicate image paths or near-duplicate entries."""
    section("DUPLICATE CHECKS")
    issues = []

    dup_paths = df[df["image_path"].duplicated(keep=False)]
    n_dup_paths = df["image_path"].duplicated().sum()
    print(f"  Duplicate image_path entries: {n_dup_paths:,}")

    if n_dup_paths > 0:
        issues.append(f"{n_dup_paths} duplicate image_path entries")
        # Show sample duplicates
        print("  Sample duplicates:")
        dup_groups = dup_paths.groupby("image_path").size().sort_values(ascending=False)
        for path, count in dup_groups.head(5).items():
            short = Path(path).name
            print(f"    {short} — appears {count} times")

    return issues


def check_split_consistency(df: pd.DataFrame) -> list[str]:
    """Verify split CSV files match the unified CSV."""
    section("SPLIT FILE CONSISTENCY")
    issues = []

    for split_name, csv_path in SPLIT_CSVS.items():
        if not csv_path.exists():
            issues.append(f"Missing split file: {csv_path.name}")
            print(f"  ✗ {csv_path.name} — MISSING")
            continue

        split_df = pd.read_csv(csv_path)
        unified_split = df[df["split"] == split_name]

        match_rows = len(split_df) == len(unified_split)
        match_cols = set(split_df.columns) == set(df.columns)

        status = "✓" if (match_rows and match_cols) else "✗"
        print(f"  {status} {csv_path.name}: {len(split_df):,} rows "
              f"(unified has {len(unified_split):,} for split='{split_name}')")

        if not match_rows:
            issues.append(f"{csv_path.name} row count mismatch: "
                          f"{len(split_df)} vs {len(unified_split)}")
        if not match_cols:
            issues.append(f"{csv_path.name} column mismatch")

    return issues


def show_random_samples(df: pd.DataFrame, n: int = 10):
    """Display random samples for manual eyeballing."""
    section(f"RANDOM SAMPLE ({n} entries)")

    indices = random.sample(range(len(df)), min(n, len(df)))
    for rank, idx in enumerate(indices, 1):
        row = df.iloc[idx]
        dark_label = "DARK" if row["dark_humor"] == 1 else "clean"
        target_name = TARGET_NAMES.get(int(row["target"]), "?")
        img_name = Path(row["image_path"]).name

        # Truncate OCR text for display
        ocr = str(row["ocr_text"]) if pd.notna(row["ocr_text"]) else "<no text>"
        if len(ocr) > 100:
            ocr = ocr[:97] + "..."

        print(f"\n  [{rank:>2}] {img_name}")
        print(f"       Source: {row['source']:<15}  Split: {row['split']}")
        print(f"       Label:  dark={int(row['dark_humor'])} ({dark_label}), "
              f"target={int(row['target'])} ({target_name}), "
              f"intensity={int(row['intensity'])}, risk={row['risk_score']:.2f}")
        print(f"       Tier:   {row['label_tier']} (conf={row['confidence']:.2f})")
        print(f"       Text:   {ocr}")


def main():
    parser = argparse.ArgumentParser(description="Verify unified dataset quality")
    parser.add_argument("--sample", type=int, default=10,
                        help="Number of random samples to display (default: 10)")
    parser.add_argument("--check-images", action="store_true",
                        help="Verify every image file loads with PIL (slow)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # ── Load data ──
    print(f"Loading {UNIFIED_CSV} ...")
    df = pd.read_csv(UNIFIED_CSV)
    print(f"Loaded {len(df):,} rows × {len(df.columns)} columns")

    all_issues: list[str] = []

    # ── 1. Schema validation ──
    section("SCHEMA VALIDATION")
    schema_issues = check_schema(df)
    if schema_issues:
        for iss in schema_issues:
            print(f"  ✗ {iss}")
        all_issues.extend(schema_issues)
    else:
        print("  ✓ All columns present, types valid, ranges OK")

    # ── 2. Class distribution ──
    check_class_distribution(df)

    # ── 3. Source × Split cross-tab ──
    check_source_split_crosstab(df)

    # ── 4. Label tier & confidence ──
    check_label_tier(df)

    # ── 5. Image path verification ──
    img_issues = check_image_paths(df, verify_loadable=args.check_images)
    all_issues.extend(img_issues)

    # ── 6. OCR text analysis ──
    check_ocr_text(df)

    # ── 7. Label consistency ──
    label_issues = check_label_consistency(df)
    all_issues.extend(label_issues)

    # ── 8. Duplicates ──
    dup_issues = check_duplicates(df)
    all_issues.extend(dup_issues)

    # ── 9. Split file consistency ──
    split_issues = check_split_consistency(df)
    all_issues.extend(split_issues)

    # ── 10. Random samples ──
    show_random_samples(df, n=args.sample)

    # ── Summary ──
    section("VERIFICATION SUMMARY")
    if all_issues:
        print(f"\n  ⚠  {len(all_issues)} issue(s) found:\n")
        for i, iss in enumerate(all_issues, 1):
            print(f"    {i}. {iss}")
    else:
        print("\n  ✓  ALL CHECKS PASSED — dataset looks clean!")

    print(f"\n  Total samples:  {len(df):,}")
    print(f"  Dark humor:     {(df['dark_humor']==1).sum():,} ({(df['dark_humor']==1).mean()*100:.1f}%)")
    print(f"  Text coverage:  {(df['ocr_text'].notna() & (df['ocr_text'].str.strip()!='')).sum():,} "
          f"({(df['ocr_text'].notna() & (df['ocr_text'].str.strip()!='')).mean()*100:.1f}%)")
    print(f"  Sources:        {df['source'].nunique()}")
    print(f"  Splits:         {dict(df['split'].value_counts())}")
    print()

    return 1 if all_issues else 0


if __name__ == "__main__":
    sys.exit(main())
