#!/usr/bin/env python3
"""
label_mapping.py — Map all academic dataset labels → unified D-Humor schema.

Unified schema columns:
    image_path      : str   — relative path from raw_datasets root
    ocr_text        : str   — meme text (from dataset or blank for OCR later)
    dark_humor      : int   — 0 or 1
    target          : int   — 0=None, 1=Racist, 2=Sexist, 3=Mental_Health,
                              4=Violence/Death, 5=Religion/Political, 6=Disability
    intensity       : int   — 0=none, 1=mild, 2=moderate, 3=severe
    risk_score      : float — 0.0–1.0 composite
    source          : str   — dataset name
    split           : str   — train/val/test
    label_tier      : str   — gold / silver
    confidence      : float — 0.0–1.0 label confidence

Usage:
    python label_mapping.py                    # map all datasets
    python label_mapping.py --only d_humor     # map single dataset
    python label_mapping.py --stats            # show stats only (no write)
"""

import argparse
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import numpy as np

# ─── CONFIG ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent          # final_project/
RAW_DIR = BASE_DIR / "data" / "raw_datasets"
DHUMOR_DIR = Path(r"D:\SemVI\NLP PROJ\D-Humor Dataset")
OUTPUT_DIR = BASE_DIR / "data" / "mapped"

# Target label codes
TARGET_MAP = {
    0: "None",
    1: "Racist",
    2: "Sexist",
    3: "Mental_Health",
    4: "Violence/Death",
    5: "Religion/Political",
    6: "Disability",
}

# Reverse lookup for target names → codes
TARGET_NAME_TO_CODE = {
    # D-Humor original labels
    "Race/Ethnicity": 1,
    "Gender/Sex-Related Topics": 2,
    "Mental Health": 3,
    "Violence/Death": 4,
    "Religion": 5,
    "Other": 0,         # "Other" in D-Humor → None (catch-all)
    "Disability": 6,
    # MMHS150K labels
    "Racist": 1,
    "Sexist": 2,
    "Homophobe": 2,     # map to Sexist (gender/orientation cluster)
    "Religion": 5,
    "OtherHate": 0,     # generic hate → None target
    "NotHate": 0,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ─── RISK SCORE ──────────────────────────────────────────────────────────────

def compute_risk_score(dark: int, intensity: int, target: int) -> float:
    """
    Composite risk score:
        base = 0.0 if not dark, else 0.3
        + intensity component (0, 0.1, 0.25, 0.4)
        + target severity bonus (0 or 0.1–0.3)
    Clamped to [0.0, 1.0].
    """
    if dark == 0:
        return 0.0
    base = 0.3
    intensity_bonus = {0: 0.0, 1: 0.1, 2: 0.25, 3: 0.4}[intensity]
    # Higher risk for violence/death, disability, mental health
    target_severity = {
        0: 0.0,   # None
        1: 0.15,  # Racist
        2: 0.10,  # Sexist
        3: 0.20,  # Mental Health
        4: 0.25,  # Violence/Death
        5: 0.10,  # Religion/Political
        6: 0.20,  # Disability
    }[target]
    return min(1.0, round(base + intensity_bonus + target_severity, 3))


# ─── DATASET MAPPERS ─────────────────────────────────────────────────────────

def map_d_humor() -> pd.DataFrame:
    """D-Humor — gold-standard dataset."""
    xlsx_path = DHUMOR_DIR / "Dataset.xlsx"
    if not xlsx_path.exists():
        log.warning(f"D-Humor annotations not found: {xlsx_path}")
        return pd.DataFrame()

    df = pd.read_excel(xlsx_path)
    log.info(f"D-Humor: loaded {len(df)} rows from Dataset.xlsx")

    rows = []
    for _, r in df.iterrows():
        img_name = str(r["post id"]).strip()
        img_path = DHUMOR_DIR / "Images" / img_name

        # Check image exists (might have been deduped — shouldn't for gold tier)
        if not img_path.exists():
            continue

        dark = 1 if str(r.get("Final Dark", "")).strip().lower() == "yes" else 0

        # Target
        target_str = str(r.get("Final Target", "")).strip()
        target = TARGET_NAME_TO_CODE.get(target_str, 0) if dark == 1 else 0

        # Intensity
        raw_int = r.get("Final Intensity", 0)
        try:
            intensity = int(float(raw_int)) if dark == 1 and pd.notna(raw_int) else 0
        except (ValueError, TypeError):
            intensity = 0
        intensity = max(0, min(3, intensity))  # clamp

        rows.append({
            "image_path": str(img_path),
            "ocr_text": "",
            "dark_humor": dark,
            "target": target,
            "intensity": intensity,
            "risk_score": compute_risk_score(dark, intensity, target),
            "source": "d_humor",
            "split": "test",   # ALL D-Humor reserved for test (gold benchmark)
            "label_tier": "gold",
            "confidence": 0.95,
        })

    result = pd.DataFrame(rows)
    log.info(f"D-Humor: {len(result)} mapped ({result['dark_humor'].sum()} dark)")
    return result


def map_memotion() -> pd.DataFrame:
    """
    Memotion 7K — map offensive+humour → dark_humor, intensity from ordinal scale.
    
    Mapping logic:
        offensive = hateful_offensive → dark=1, intensity=3
        offensive = very_offensive   → dark=1, intensity=2
        offensive = slight           → dark=1, intensity=1
        offensive = not_offensive    → dark=0 (unless humour is very dark, see below)
        
    For non-offensive but humour=hilarious+sarcasm=very_twisted → dark=1, intensity=1
    (captures dark humor that isn't necessarily "offensive" in label but is dark)
    """
    labels_path = RAW_DIR / "memotion" / "memotion_dataset_7k" / "labels.csv"
    images_dir = RAW_DIR / "memotion" / "memotion_dataset_7k" / "images"

    if not labels_path.exists():
        log.warning(f"Memotion labels not found: {labels_path}")
        return pd.DataFrame()

    df = pd.read_csv(labels_path)
    log.info(f"Memotion: loaded {len(df)} rows")

    rows = []
    for _, r in df.iterrows():
        img_name = str(r.get("image_name", "")).strip()
        img_path = images_dir / img_name

        if not img_path.exists():
            continue

        offensive = str(r.get("offensive", "")).strip().lower()
        humour = str(r.get("humour", "")).strip().lower()
        sarcasm = str(r.get("sarcasm", "")).strip().lower()
        sentiment = str(r.get("overall_sentiment", "")).strip().lower()
        ocr = str(r.get("text_corrected", "")) if pd.notna(r.get("text_corrected")) else ""

        # Primary: offensive level determines dark_humor
        if offensive in ("hateful_offensive",):
            dark, intensity = 1, 3
        elif offensive in ("very_offensive",):
            dark, intensity = 1, 2
        elif offensive in ("slight",):
            dark, intensity = 1, 1
        else:
            # Secondary: dark humor via sarcasm + sentiment combo
            if sarcasm == "very_twisted" and sentiment in ("very_negative", "negative"):
                dark, intensity = 1, 1
            else:
                dark, intensity = 0, 0

        # Target: Memotion doesn't have target categories → 0 (None)
        target = 0

        # Confidence: higher for extreme labels, lower for ambiguous middle
        if offensive in ("hateful_offensive", "not_offensive"):
            conf = 0.85
        elif offensive in ("very_offensive",):
            conf = 0.80
        else:
            conf = 0.70  # slight offensive / secondary mapping = less certain

        rows.append({
            "image_path": str(img_path),
            "ocr_text": ocr,
            "dark_humor": dark,
            "target": target,
            "intensity": intensity,
            "risk_score": compute_risk_score(dark, intensity, target),
            "source": "memotion",
            "split": "",  # assigned later
            "label_tier": "silver",
            "confidence": conf,
        })

    result = pd.DataFrame(rows)
    log.info(f"Memotion: {len(result)} mapped ({result['dark_humor'].sum()} dark)")
    return result


def map_harmeme() -> pd.DataFrame:
    """
    HarMeme — map harmful/not + target to our schema.
    
    Labels list: [harm_level, target?]
        harm_level: "not harmful", "somewhat harmful", "very harmful"
        target (optional): "individual", "organization", "community", "society"
    
    Mapping:
        very harmful → dark=1, intensity=3
        somewhat harmful → dark=1, intensity=2
        not harmful → dark=0
    """
    annot_dir = RAW_DIR / "harmeme" / "mmf-master" / "data" / "datasets" / "memes" / "defaults"
    images_dir = annot_dir / "images"
    annot_files = {
        "train": annot_dir / "annotations" / "train.jsonl",
        "val": annot_dir / "annotations" / "val.jsonl",
        "test": annot_dir / "annotations" / "test.jsonl",
    }

    rows = []
    for split_name, fpath in annot_files.items():
        if not fpath.exists():
            log.warning(f"HarMeme {split_name} annotations not found: {fpath}")
            continue

        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)

                img_name = entry.get("image", "")
                img_path = images_dir / img_name
                if not img_path.exists():
                    continue

                labels = entry.get("labels", [])
                text = entry.get("text", "")

                # Parse harm level
                harm_level = labels[0] if labels else "not harmful"
                harm_level = harm_level.strip().lower()

                if "very harmful" in harm_level:
                    dark, intensity = 1, 3
                elif "somewhat harmful" in harm_level:
                    dark, intensity = 1, 2
                else:
                    dark, intensity = 0, 0

                # HarMeme targets are individual/org/community/society
                # These don't map cleanly to our categories → target=0
                target = 0

                conf = 0.85 if dark == 0 or "very" in harm_level else 0.75

                rows.append({
                    "image_path": str(img_path),
                    "ocr_text": text,
                    "dark_humor": dark,
                    "target": target,
                    "intensity": intensity,
                    "risk_score": compute_risk_score(dark, intensity, target),
                    "source": "harmeme",
                    "split": split_name,
                    "label_tier": "silver",
                    "confidence": conf,
                })

    result = pd.DataFrame(rows)
    log.info(f"HarMeme: {len(result)} mapped ({result['dark_humor'].sum()} dark)")
    return result


def map_mmhs150k() -> pd.DataFrame:
    """
    MMHS150K — 3 annotator labels per image, majority vote.
    
    Label codes: 0=NotHate, 1=Racist, 2=Sexist, 3=Homophobe, 4=Religion, 5=OtherHate
    
    Mapping:
        majority = NotHate → dark=0
        majority = Racist  → dark=1, target=1
        majority = Sexist  → dark=1, target=2
        majority = Homophobe → dark=1, target=2 (gender/orientation cluster)
        majority = Religion → dark=1, target=5
        majority = OtherHate → dark=1, target=0
    
    Intensity heuristic: unanimous = 3, 2/3 agree = 2, all disagree = 1
    """
    gt_path = RAW_DIR / "mmhs150k" / "MMHS150K_GT.json"
    img_dir = RAW_DIR / "mmhs150k" / "img_resized"
    splits_dir = RAW_DIR / "mmhs150k" / "splits"

    if not gt_path.exists():
        log.warning(f"MMHS150K ground truth not found: {gt_path}")
        return pd.DataFrame()

    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    log.info(f"MMHS150K: loaded {len(gt)} entries from GT.json")

    # Load split assignments
    split_map = {}
    for split_name in ("train", "val", "test"):
        split_file = splits_dir / f"{split_name}_ids.txt"
        if split_file.exists():
            with open(split_file, "r") as f:
                for line in f:
                    tid = line.strip()
                    if tid:
                        split_map[tid] = split_name

    # Label code → name for mapping
    MMHS_LABEL_NAMES = {
        0: "NotHate", 1: "Racist", 2: "Sexist",
        3: "Homophobe", 4: "Religion", 5: "OtherHate",
    }

    rows = []
    missing_img = 0
    for tweet_id, entry in gt.items():
        # Image path: tweet_id.jpg in img_resized/
        img_path = img_dir / f"{tweet_id}.jpg"
        if not img_path.exists():
            missing_img += 1
            continue

        labels = entry.get("labels", [])
        tweet_text = entry.get("tweet_text", "")
        split = split_map.get(str(tweet_id), "train")

        if len(labels) < 3:
            continue

        # Majority vote
        vote_counts = Counter(labels)
        majority_label, majority_count = vote_counts.most_common(1)[0]

        label_name = MMHS_LABEL_NAMES.get(majority_label, "NotHate")

        if label_name == "NotHate":
            dark, target = 0, 0
        else:
            dark = 1
            target = TARGET_NAME_TO_CODE.get(label_name, 0)

        # Intensity from agreement level
        if dark == 1:
            if majority_count == 3:
                intensity = 3   # all 3 annotators agree on hate category
            elif majority_count == 2:
                intensity = 2   # 2/3 agree
            else:
                intensity = 1   # all disagree (pick mode arbitrarily)
        else:
            intensity = 0

        # Confidence from annotator agreement
        conf = round(majority_count / 3.0, 2)  # 0.33, 0.67, 1.0

        rows.append({
            "image_path": str(img_path),
            "ocr_text": tweet_text,
            "dark_humor": dark,
            "target": target,
            "intensity": intensity,
            "risk_score": compute_risk_score(dark, intensity, target),
            "source": "mmhs150k",
            "split": split,
            "label_tier": "silver",
            "confidence": conf,
        })

    if missing_img > 0:
        log.warning(f"MMHS150K: {missing_img} images missing (deduped or not downloaded)")

    result = pd.DataFrame(rows)
    log.info(f"MMHS150K: {len(result)} mapped ({result['dark_humor'].sum()} dark)")
    return result


def map_propaganda() -> pd.DataFrame:
    """
    Propaganda Memes — multi-label propaganda techniques.
    
    Any propaganda technique present → dark=1 (propaganda is manipulative content).
    Intensity: 1 technique=1, 2-3=2, 4+=3.
    Target: some techniques map to specific targets via keywords.
    """
    prop_dir = RAW_DIR / "propaganda_memes" / "SEMEVAL-2021-task6-corpus-main" / "data"
    
    # Paths for annotations
    task1_files = {
        "train": prop_dir / "training_set_task1.txt",
        "val": prop_dir / "dev_set_task1.txt",
        "test": prop_dir / "test_set_task1.txt",
    }
    # Image directories
    img_dirs = {
        "train": prop_dir / "training_task3" / "training_set_task3",
        "val": prop_dir / "dev_task3" / "dev_set_task3_labeled",
        "test": prop_dir / "test_task3" / "test_set_task3",
    }

    # Propaganda techniques that hint at specific targets
    TECHNIQUE_TO_TARGET = {
        "Reductio ad hitlerum": 1,       # Racist / ethnic comparison
        "Flag-waving": 5,                # Political/Religious
        "Appeal to authority": 5,         # Political
        "Name calling/Labeling": 0,       # Generic
        "Smears": 0,
        "Appeal to fear/prejudice": 0,
    }

    rows = []
    for split_name, task1_path in task1_files.items():
        if not task1_path.exists():
            log.warning(f"Propaganda {split_name} task1 not found: {task1_path}")
            continue

        with open(task1_path, "r", encoding="utf-8") as f:
            entries = json.load(f)

        img_dir = img_dirs.get(split_name)

        # Build lookup: annotation id → image file
        # Image names are like "128_image.png" or "100_image_batch_2.png"
        # Annotation ids are like "128" or "100_batch_2"
        # Pattern: remove "_image" from stem to get the annotation id
        img_lookup = {}
        if img_dir and img_dir.exists():
            for img_file in img_dir.iterdir():
                if img_file.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    stem = img_file.stem
                    # Remove "_image" to reconstruct annotation id
                    annot_id = stem.replace("_image", "")
                    img_lookup[annot_id] = img_file

        for entry in entries:
            eid = str(entry.get("id", ""))
            labels = entry.get("labels", [])
            text = entry.get("text", "")

            # Find image file via lookup
            img_path = img_lookup.get(eid)

            if img_path is None:
                continue

            n_tech = len(labels)
            if n_tech == 0:
                dark, intensity, target = 0, 0, 0
                conf = 0.80
            else:
                dark = 1
                # Intensity from technique count
                if n_tech >= 4:
                    intensity = 3
                elif n_tech >= 2:
                    intensity = 2
                else:
                    intensity = 1

                # Target: pick from most specific technique
                target = 0
                for tech in labels:
                    t = TECHNIQUE_TO_TARGET.get(tech, 0)
                    if t != 0:
                        target = t
                        break

                conf = 0.75  # propaganda → dark is a loose mapping

            rows.append({
                "image_path": str(img_path),
                "ocr_text": text,
                "dark_humor": dark,
                "target": target,
                "intensity": intensity,
                "risk_score": compute_risk_score(dark, intensity, target),
                "source": "propaganda_memes",
                "split": split_name,
                "label_tier": "silver",
                "confidence": conf,
            })

    result = pd.DataFrame(rows)
    if len(result) > 0:
        log.info(f"Propaganda: {len(result)} mapped ({result['dark_humor'].sum()} dark)")
    else:
        log.warning("Propaganda: 0 images matched!")
    return result


def map_tamil_troll() -> pd.DataFrame:
    """
    Tamil Troll Memes — binary troll/not_troll.
    
    Mapping:
        troll → dark=1, intensity=1 (mild — troll ≠ necessarily severe dark humor)
        not_troll → dark=0
    
    Target = 0 (None) — troll memes are typically general humor, no specific target category.
    """
    tamil_dir = RAW_DIR / "tamil_troll" / "Tamil_troll_memes"

    # Train: labels are encoded in filename prefix
    train_csv = tamil_dir / "train_captions.csv"
    train_img_dir = tamil_dir / "train_images" / "uploaded_tamil_memes"

    # Test: labels in separate file
    test_labels = tamil_dir / "gold_labels_for_test.csv"
    test_img_dir = tamil_dir / "test_images" / "test_img"

    rows = []

    # --- Train split ---
    if train_csv.exists():
        tdf = pd.read_csv(train_csv)
        for _, r in tdf.iterrows():
            img_name = str(r.get("imagename", "")).strip()
            img_path = train_img_dir / img_name
            if not img_path.exists():
                continue

            caption = str(r.get("captions", "")) if pd.notna(r.get("captions")) else ""

            # Label from filename prefix
            if img_name.lower().startswith("troll"):
                dark, intensity = 1, 1
            else:
                dark, intensity = 0, 0

            rows.append({
                "image_path": str(img_path),
                "ocr_text": caption,
                "dark_humor": dark,
                "target": 0,
                "intensity": intensity,
                "risk_score": compute_risk_score(dark, intensity, 0),
                "source": "tamil_troll",
                "split": "train",
                "label_tier": "silver",
                "confidence": 0.80,
            })

    # --- Test split ---
    if test_labels.exists():
        test_df = pd.read_csv(test_labels)
        for _, r in test_df.iterrows():
            img_name = str(r.get("ref_caption", "")).strip()
            label = str(r.get("label", "")).strip().lower()
            img_path = test_img_dir / img_name
            if not img_path.exists():
                continue

            if label == "troll":
                dark, intensity = 1, 1
            else:
                dark, intensity = 0, 0

            rows.append({
                "image_path": str(img_path),
                "ocr_text": "",
                "dark_humor": dark,
                "target": 0,
                "intensity": intensity,
                "risk_score": compute_risk_score(dark, intensity, 0),
                "source": "tamil_troll",
                "split": "test",
                "label_tier": "silver",
                "confidence": 0.85,  # gold labels file → higher confidence
            })

    result = pd.DataFrame(rows)
    log.info(f"Tamil Troll: {len(result)} mapped ({result['dark_humor'].sum()} dark)")
    return result


# ─── SPLIT ASSIGNMENT ─────────────────────────────────────────────────────────

def assign_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Assign train/val/test splits for rows that don't have one yet.
    - D-Humor: always test (gold benchmark)
    - Datasets with native splits: keep them
    - Others: 70/15/15 stratified on dark_humor
    """
    # Rows that already have splits assigned
    has_split = df["split"].str.len() > 0

    # For unassigned rows, stratified 70/15/15
    unsplit = df[~has_split].copy()
    if len(unsplit) > 0:
        rng = np.random.RandomState(seed)
        indices = unsplit.index.to_numpy().copy()
        rng.shuffle(indices)

        n = len(indices)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        splits = pd.Series("", index=unsplit.index)
        splits.iloc[:n_train] = "train"
        splits.iloc[n_train:n_train + n_val] = "val"
        splits.iloc[n_train + n_val:] = "test"

        # Shuffle back to randomize
        splits = splits.sample(frac=1, random_state=seed)
        df.loc[~has_split, "split"] = splits.values

    return df


# ─── STATS ────────────────────────────────────────────────────────────────────

def print_stats(df: pd.DataFrame):
    """Print comprehensive dataset statistics."""
    print("\n" + "=" * 70)
    print("UNIFIED DATASET STATISTICS")
    print("=" * 70)

    print(f"\nTotal samples: {len(df):,}")
    print(f"Dark humor:    {df['dark_humor'].sum():,} ({100*df['dark_humor'].mean():.1f}%)")
    print(f"Non-dark:      {(df['dark_humor']==0).sum():,} ({100*(df['dark_humor']==0).mean():.1f}%)")

    print("\n--- By Source ---")
    src_stats = df.groupby("source").agg(
        count=("dark_humor", "size"),
        dark=("dark_humor", "sum"),
        pct_dark=("dark_humor", "mean"),
    ).sort_values("count", ascending=False)
    src_stats["pct_dark"] = (src_stats["pct_dark"] * 100).round(1)
    print(src_stats.to_string())

    print("\n--- By Split ---")
    split_stats = df.groupby("split").agg(
        count=("dark_humor", "size"),
        dark=("dark_humor", "sum"),
        pct_dark=("dark_humor", "mean"),
    )
    split_stats["pct_dark"] = (split_stats["pct_dark"] * 100).round(1)
    print(split_stats.to_string())

    print("\n--- By Label Tier ---")
    tier_stats = df.groupby("label_tier").agg(
        count=("dark_humor", "size"),
        dark=("dark_humor", "sum"),
        mean_conf=("confidence", "mean"),
    )
    tier_stats["mean_conf"] = tier_stats["mean_conf"].round(3)
    print(tier_stats.to_string())

    print("\n--- Target Distribution (dark=1 only) ---")
    dark_df = df[df["dark_humor"] == 1]
    target_dist = dark_df["target"].value_counts().sort_index()
    for code, count in target_dist.items():
        name = TARGET_MAP.get(code, "?")
        print(f"  {code} ({name:20s}): {count:,}")

    print("\n--- Intensity Distribution (dark=1 only) ---")
    int_dist = dark_df["intensity"].value_counts().sort_index()
    int_labels = {0: "none", 1: "mild", 2: "moderate", 3: "severe"}
    for level, count in int_dist.items():
        print(f"  {level} ({int_labels.get(level, '?'):10s}): {count:,}")

    print("\n--- Risk Score Distribution ---")
    print(f"  mean:   {df['risk_score'].mean():.3f}")
    print(f"  median: {df['risk_score'].median():.3f}")
    print(f"  max:    {df['risk_score'].max():.3f}")
    print(f"  >0.5:   {(df['risk_score'] > 0.5).sum():,}")
    print(f"  >0.7:   {(df['risk_score'] > 0.7).sum():,}")

    print("\n--- OCR Text Coverage ---")
    has_text = df["ocr_text"].str.len() > 0
    print(f"  With text: {has_text.sum():,} ({100*has_text.mean():.1f}%)")
    print(f"  Empty:     {(~has_text).sum():,} ({100*(~has_text).mean():.1f}%)")

    print("=" * 70)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

MAPPERS = {
    "d_humor": map_d_humor,
    "memotion": map_memotion,
    "harmeme": map_harmeme,
    "mmhs150k": map_mmhs150k,
    "propaganda_memes": map_propaganda,
    "tamil_troll": map_tamil_troll,
}


def main():
    parser = argparse.ArgumentParser(description="Map dataset labels → unified D-Humor schema")
    parser.add_argument("--only", type=str, help="Map only this dataset")
    parser.add_argument("--stats", action="store_true", help="Print stats only, don't write files")
    parser.add_argument("--no-split", action="store_true", help="Skip split assignment")
    args = parser.parse_args()

    datasets_to_map = [args.only] if args.only else list(MAPPERS.keys())

    all_dfs = []
    for name in datasets_to_map:
        if name not in MAPPERS:
            log.error(f"Unknown dataset: {name}. Available: {list(MAPPERS.keys())}")
            sys.exit(1)
        log.info(f"Mapping {name}...")
        df = MAPPERS[name]()
        if len(df) > 0:
            all_dfs.append(df)

    if not all_dfs:
        log.error("No data mapped!")
        sys.exit(1)

    unified = pd.concat(all_dfs, ignore_index=True)
    log.info(f"Combined: {len(unified):,} total samples")

    # Assign splits for rows without one
    if not args.no_split:
        unified = assign_splits(unified)

    # Print stats
    print_stats(unified)

    if args.stats:
        return

    # Write output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Full dataset
    out_full = OUTPUT_DIR / "unified_labels.csv"
    unified.to_csv(out_full, index=False)
    log.info(f"Wrote full dataset: {out_full} ({len(unified):,} rows)")

    # Per-split files
    for split_name in ("train", "val", "test"):
        split_df = unified[unified["split"] == split_name]
        out_split = OUTPUT_DIR / f"labels_{split_name}.csv"
        split_df.to_csv(out_split, index=False)
        log.info(f"Wrote {split_name}: {out_split} ({len(split_df):,} rows)")

    # Summary report
    report = {
        "total": len(unified),
        "dark_count": int(unified["dark_humor"].sum()),
        "non_dark_count": int((unified["dark_humor"] == 0).sum()),
        "by_source": unified.groupby("source")["dark_humor"].agg(["size", "sum"]).rename(
            columns={"size": "total", "sum": "dark"}
        ).to_dict("index"),
        "by_split": unified.groupby("split")["dark_humor"].agg(["size", "sum"]).rename(
            columns={"size": "total", "sum": "dark"}
        ).to_dict("index"),
        "mean_confidence": round(float(unified["confidence"].mean()), 3),
    }
    report_path = OUTPUT_DIR / "mapping_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Wrote report: {report_path}")


if __name__ == "__main__":
    main()
