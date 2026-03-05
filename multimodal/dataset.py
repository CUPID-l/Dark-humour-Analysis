"""
Phase 1, Step 1.2 — Multimodal Meme Dataset (PyTorch Dataset)
==============================================================
Unified data loader for all 6 sources:
  - Returns image tensor + 3 tokenized text representations + 4 labels + metadata
  - Text branches: custom BiLSTM tokens, CLIP text tokens, RoBERTa text tokens
  - Handles missing images (fallback to black tensor) and missing text (empty string)
  - Tier-aware sample weighting via label_tier column

Returned per sample:
  {
    "image":          (3, 224, 224)    — preprocessed for CLIP ViT-B/32
    "bilstm_ids":     (max_length,)    — custom tokenizer IDs
    "bilstm_mask":    (max_length,)    — 1 = real token, 0 = padding
    "clip_text":      str              — raw text (CLIP tokenizes internally)
    "roberta_text":   str              — raw text (RoBERTa tokenizes internally)
    "dark_humor":     int  {0, 1}
    "target":         int  {0..6}
    "intensity":      int  {0..2}
    "risk_score":     float [0, 1]
    "source":         str
    "label_tier":     str  {gold, silver}
    "confidence":     float [0, 1]
    "image_path":     str              — for debugging
  }

Usage:
    from multimodal.dataset import MultimodalMemeDataset
    ds = MultimodalMemeDataset("train")
    sample = ds[0]
"""

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent  # final_project/
FINAL_DIR = BASE / "data" / "final"
VOCAB_DIR = BASE / "data" / "vocab"


# ─── Image Transforms ────────────────────────────────────────────────────────
# CLIP ViT-B/32 expects 224×224, normalized to its custom mean/std.
# We replicate the official CLIP preprocessing here so images are ready
# for the CLIP image encoder AND the BiLSTM-supporting visual branch.

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

def get_image_transform(split: str = "train") -> transforms.Compose:
    """
    Returns image transforms appropriate for the split.
    Train: random crop + horizontal flip for augmentation.
    Val/test: center crop only (deterministic).
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])


# ─── Label Encoding Maps ─────────────────────────────────────────────────────
# These match the schema defined in PROJECT_PLAN §3.6 and label_mapping.py

TARGET_CLASSES = [
    "None",              # 0
    "Racist",            # 1
    "Sexist",            # 2
    "Mental_Health",     # 3
    "Violence_Death",    # 4
    "Religion_Political",# 5
    "Disability",        # 6
]

INTENSITY_CLASSES = [
    "None",    # 0  (dark_humor=0)
    "Mild",    # 1
    "Moderate",# 2
    "Severe",  # 3  — actually stored as 0-2 after mapping, but original was 1-3
]

NUM_TARGETS = 7
NUM_INTENSITIES = 3  # 0, 1, 2


# ─── Dataset Class ────────────────────────────────────────────────────────────

class MultimodalMemeDataset(Dataset):
    """
    PyTorch Dataset for multimodal meme classification.
    
    Loads from the unified CSVs produced by final_assembly.py.
    Provides image tensors, triple-tokenized text, and all 4 label heads.
    """

    def __init__(
        self,
        split: str = "train",
        data_dir: Optional[Path] = None,
        vocab_dir: Optional[Path] = None,
        max_length: int = 128,
        return_raw_text: bool = True,
        image_root: Optional[str] = None,
    ):
        """
        Args:
            split: One of "train", "val", "test".
            data_dir: Path to directory containing final_{split}.csv.
            vocab_dir: Path to directory containing vocab.json + vocab_meta.json.
            max_length: Max sequence length for BiLSTM tokenizer.
            return_raw_text: If True, also return raw text for CLIP/RoBERTa
                            (they tokenize internally at runtime).
            image_root: If provided, prepend this path to each image_path from CSV.
                        Use when CSVs contain filename-only paths (Colab setup).
        """
        assert split in ("train", "val", "test"), f"Invalid split: {split}"

        self.split = split
        self.data_dir = Path(data_dir) if data_dir else FINAL_DIR
        self.vocab_dir = Path(vocab_dir) if vocab_dir else VOCAB_DIR
        self.max_length = max_length
        self.return_raw_text = return_raw_text
        self.image_root = Path(image_root) if image_root else None

        # Load CSV
        csv_path = self.data_dir / f"final_{split}.csv"
        self.df = pd.read_csv(csv_path)
        print(f"[Dataset] Loaded {len(self.df):,} samples from {csv_path.name} "
              f"({split})")

        # Load custom tokenizer vocabulary
        vocab_path = self.vocab_dir / "vocab.json"
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.token2id = json.load(f)
        self.pad_id = self.token2id.get("<PAD>", 0)
        self.unk_id = self.token2id.get("<UNK>", 1)
        self.bos_id = self.token2id.get("<BOS>", 2)
        self.eos_id = self.token2id.get("<EOS>", 3)
        print(f"[Dataset] Loaded vocab: {len(self.token2id):,} tokens")

        # Import tokenizer's normalize+tokenize functions
        from multimodal.tokenizer import tokenize as _tokenize_fn
        self._tokenize_fn = _tokenize_fn

        # Image transform
        self.transform = get_image_transform(split)

        # Placeholder black image for missing files
        self._black_image = torch.zeros(3, 224, 224)

        # Pre-extract columns as arrays for fast indexing
        if self.image_root:
            self._image_paths = [
                str(self.image_root / os.path.basename(p))
                for p in self.df["image_path"].values
            ]
        else:
            self._image_paths = self.df["image_path"].values
        self._texts = self.df["ocr_text"].fillna("").values
        self._dark_humor = self.df["dark_humor"].values.astype(np.int64)
        self._target = self.df["target"].values.astype(np.int64)
        self._intensity = self.df["intensity"].values.astype(np.int64)
        self._risk_score = self.df["risk_score"].values.astype(np.float32)
        self._source = self.df["source"].values
        self._label_tier = self.df["label_tier"].values
        self._confidence = self.df["confidence"].values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def _encode_text(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Tokenize text using our custom tokenizer for the BiLSTM branch.
        Returns (token_ids, attention_mask) as LongTensors.
        """
        tokens = self._tokenize_fn(text)

        # Token → ID
        ids = [self.token2id.get(tok, self.unk_id) for tok in tokens]

        # Add BOS/EOS
        ids = [self.bos_id] + ids + [self.eos_id]

        # Truncate
        if len(ids) > self.max_length:
            ids = ids[: self.max_length - 1] + [self.eos_id]

        # Build attention mask before padding
        real_len = len(ids)
        mask = [1] * real_len + [0] * (self.max_length - real_len)

        # Pad
        ids = ids + [self.pad_id] * (self.max_length - real_len)

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
        )

    def _load_image(self, path: str) -> torch.Tensor:
        """
        Load and transform an image. Returns black tensor on failure.
        """
        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img)
        except Exception:
            return self._black_image.clone()

    def __getitem__(self, idx: int) -> dict:
        # Image
        image = self._load_image(self._image_paths[idx])

        # Text — custom tokenizer for BiLSTM
        raw_text = str(self._texts[idx])
        bilstm_ids, bilstm_mask = self._encode_text(raw_text)

        sample = {
            # Tensors
            "image": image,                                    # (3, 224, 224)
            "bilstm_ids": bilstm_ids,                          # (max_length,)
            "bilstm_mask": bilstm_mask,                        # (max_length,)

            # Labels
            "dark_humor": torch.tensor(self._dark_humor[idx], dtype=torch.long),
            "target": torch.tensor(self._target[idx], dtype=torch.long),
            "intensity": torch.tensor(self._intensity[idx], dtype=torch.long),
            "risk_score": torch.tensor(self._risk_score[idx], dtype=torch.float32),

            # Metadata (not tensors — used for weighting / debugging)
            "source": self._source[idx],
            "label_tier": self._label_tier[idx],
            "confidence": float(self._confidence[idx]),
            "image_path": self._image_paths[idx],
        }

        # Raw text for CLIP and RoBERTa tokenizers (they tokenize at runtime)
        if self.return_raw_text:
            sample["clip_text"] = raw_text
            sample["roberta_text"] = raw_text

        return sample

    # ─── Utility Methods ──────────────────────────────────────────────────

    def get_sample_weights(self) -> torch.Tensor:
        """
        Compute per-sample weights for WeightedRandomSampler.
        Combines TWO weighting schemes:
        
        1. Tier weights: gold=1.0, silver=0.8
           → Higher-quality labels contribute more to training.
        
        2. Class balance: inverse class frequency for dark_humor label
           → Oversamples minority class (dark jokes are ~24% of train).
        
        Final weight = tier_weight * class_weight
        """
        # Tier weights
        tier_map = {"gold": 1.0, "silver": 0.8}
        tier_weights = np.array(
            [tier_map.get(t, 0.5) for t in self._label_tier],
            dtype=np.float32,
        )

        # Class balance (dark_humor: 0 vs 1)
        class_counts = np.bincount(self._dark_humor, minlength=2).astype(np.float32)
        # Inverse frequency, normalized so mean weight ≈ 1.0
        total = class_counts.sum()
        class_weights = total / (2.0 * class_counts)  # num_classes=2
        per_sample_class_weight = class_weights[self._dark_humor]

        combined = tier_weights * per_sample_class_weight
        return torch.from_numpy(combined)

    def label_distribution(self) -> dict:
        """Return quick summary of label distributions for this split."""
        return {
            "split": self.split,
            "total": len(self.df),
            "dark_humor": {
                "yes": int((self._dark_humor == 1).sum()),
                "no": int((self._dark_humor == 0).sum()),
                "pct_dark": round(
                    (self._dark_humor == 1).sum() / len(self.df) * 100, 1
                ),
            },
            "targets": {
                TARGET_CLASSES[i]: int((self._target == i).sum())
                for i in range(NUM_TARGETS)
            },
            "tiers": {
                tier: int((self._label_tier == tier).sum())
                for tier in ["gold", "silver"]
            },
        }


# ─── Custom Collate Function ─────────────────────────────────────────────────

def meme_collate_fn(batch: list[dict]) -> dict:
    """
    Custom collate for DataLoader — handles mix of tensors and strings.
    
    Stacks tensors, keeps strings as lists.
    """
    collated = {}

    # Tensor fields — stack into batch
    tensor_keys = [
        "image", "bilstm_ids", "bilstm_mask",
        "dark_humor", "target", "intensity", "risk_score",
    ]
    for key in tensor_keys:
        collated[key] = torch.stack([s[key] for s in batch])

    # String / metadata fields — keep as lists
    str_keys = ["source", "label_tier", "image_path"]
    for key in str_keys:
        collated[key] = [s[key] for s in batch]

    # Float metadata
    collated["confidence"] = torch.tensor(
        [s["confidence"] for s in batch], dtype=torch.float32
    )

    # Raw text for CLIP/RoBERTa (if present)
    if "clip_text" in batch[0]:
        collated["clip_text"] = [s["clip_text"] for s in batch]
    if "roberta_text" in batch[0]:
        collated["roberta_text"] = [s["roberta_text"] for s in batch]

    return collated


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import time

    split = sys.argv[1] if len(sys.argv) > 1 else "train"

    print(f"=== MultimodalMemeDataset — {split} ===\n")
    ds = MultimodalMemeDataset(split=split, max_length=128)

    # Label distribution
    dist = ds.label_distribution()
    print(f"\nLabel distribution:")
    for k, v in dist.items():
        print(f"  {k}: {v}")

    # Sample 5 items
    print(f"\n--- Sampling 5 items ---")
    for i in range(min(5, len(ds))):
        t0 = time.time()
        sample = ds[i]
        elapsed = time.time() - t0

        print(f"\n[{i}] {elapsed*1000:.0f}ms")
        print(f"  image shape:  {sample['image'].shape}")
        print(f"  bilstm_ids:   {sample['bilstm_ids'][:15].tolist()}...")
        print(f"  bilstm_mask:  sum={sample['bilstm_mask'].sum().item()}")
        print(f"  dark_humor:   {sample['dark_humor'].item()}")
        print(f"  target:       {sample['target'].item()}")
        print(f"  intensity:    {sample['intensity'].item()}")
        print(f"  risk_score:   {sample['risk_score'].item():.2f}")
        print(f"  source:       {sample['source']}")
        print(f"  label_tier:   {sample['label_tier']}")
        print(f"  text:         '{sample.get('clip_text', '')[:80]}'")

    # Test collate with DataLoader
    print(f"\n--- DataLoader test (batch_size=4) ---")
    from torch.utils.data import DataLoader

    loader = DataLoader(
        ds, batch_size=4, shuffle=False,
        collate_fn=meme_collate_fn, num_workers=0,
    )
    batch = next(iter(loader))
    print(f"Batch keys: {list(batch.keys())}")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:>15}: {v.shape} {v.dtype}")
        elif isinstance(v, list):
            print(f"  {k:>15}: list[{len(v)}] — {v[0][:50] if isinstance(v[0], str) else v[0]}")

    # Sample weights
    print(f"\n--- Sample Weights ---")
    weights = ds.get_sample_weights()
    print(f"  shape: {weights.shape}")
    print(f"  min:   {weights.min():.4f}")
    print(f"  max:   {weights.max():.4f}")
    print(f"  mean:  {weights.mean():.4f}")
    print(f"  dark=1 mean weight: {weights[torch.from_numpy(ds._dark_humor) == 1].mean():.4f}")
    print(f"  dark=0 mean weight: {weights[torch.from_numpy(ds._dark_humor) == 0].mean():.4f}")

    print(f"\nDone.")
