"""
Cached Feature Dataset for Training
====================================
Loads pre-computed frozen encoder features from .pt files
instead of running CLIP/RoBERTa on the fly. This makes
training ~15x faster (features loaded from disk vs GPU encoding).

The BiLSTM branch still processes raw token IDs at training time
since it's trainable.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


BASE = Path(__file__).resolve().parent.parent   # final_project/
DATA_DIR = BASE / "data" / "final"
CACHE_DIR = BASE / "data" / "feature_cache"
VOCAB_DIR = BASE / "data" / "vocab"

# Tier weights for loss weighting
TIER_WEIGHT_MAP = {"gold": 1.0, "silver": 0.8, "bronze": 0.6}


class CachedFeatureDataset(Dataset):
    """
    Dataset that loads pre-cached frozen encoder features + raw BiLSTM tokens.
    
    Returns per sample:
        - clip_image_features: (512,) float32
        - clip_text_features:  (512,) float32
        - roberta_features:    (768,) float32
        - bilstm_ids:          (max_length,) int64
        - bilstm_mask:         (max_length,) int64
        - dark_humor:          scalar int64
        - target:              scalar int64
        - intensity:           scalar int64
        - risk_score:          scalar float32
        - tier_weight:         scalar float32
    """

    def __init__(self, split: str = "train", max_length: int = 128):
        super().__init__()
        self.split = split
        self.max_length = max_length

        # ── Load CSV metadata ────────────────────────────────────────
        csv_path = DATA_DIR / f"final_{split}.csv"
        df = pd.read_csv(csv_path)
        self.n_samples = len(df)

        # Labels — fillna(0) FIRST to avoid NaN → garbage int conversion
        # Non-dark samples have meaningless target/intensity/risk but still
        # need valid values so CrossEntropyLoss doesn't produce NaN
        self._dark_humor = df["dark_humor"].fillna(0).values.astype(np.int64)
        self._target = df["target"].fillna(0).values.astype(np.int64)
        self._intensity = df["intensity"].fillna(0).values.astype(np.int64)
        self._risk_score = df["risk_score"].fillna(0.0).values.astype(np.float32)
        
        # Clamp to valid ranges (safety against corrupt data)
        self._target = np.clip(self._target, 0, 6)
        self._intensity = np.clip(self._intensity, 0, 3)
        self._risk_score = np.clip(self._risk_score, 0.0, 1.0)
        
        # Metadata
        self._source = df["source"].values
        self._label_tier = df["label_tier"].values
        self._confidence = df["confidence"].values.astype(np.float32)
        self._texts = df["ocr_text"].fillna("").values
        
        # Tier weights
        self._tier_weights = np.array(
            [TIER_WEIGHT_MAP.get(t, 0.6) for t in self._label_tier],
            dtype=np.float32,
        )

        # ── Load cached features ─────────────────────────────────────
        self._clip_image = torch.load(
            CACHE_DIR / f"clip_image_{split}.pt", map_location="cpu", weights_only=True
        )
        self._clip_text = torch.load(
            CACHE_DIR / f"clip_text_{split}.pt", map_location="cpu", weights_only=True
        )
        self._roberta = torch.load(
            CACHE_DIR / f"roberta_{split}.pt", map_location="cpu", weights_only=True
        )

        assert self._clip_image.shape[0] == self.n_samples, \
            f"CLIP image cache size {self._clip_image.shape[0]} != dataset size {self.n_samples}"
        assert self._clip_text.shape[0] == self.n_samples
        assert self._roberta.shape[0] == self.n_samples

        # ── Tokenizer for BiLSTM ─────────────────────────────────────
        import json
        vocab_path = VOCAB_DIR / "vocab.json"
        with open(vocab_path, "r", encoding="utf-8") as f:
            self._vocab = json.load(f)
        self._pad_id = self._vocab.get("<PAD>", 0)
        self._unk_id = self._vocab.get("<UNK>", 1)

        print(f"[CachedDataset] Loaded {self.n_samples:,} samples for {split}")
        print(f"  Features: CLIP-img {self._clip_image.shape}, "
              f"CLIP-txt {self._clip_text.shape}, "
              f"RoBERTa {self._roberta.shape}")

    def __len__(self) -> int:
        return self.n_samples

    def _tokenize(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize text for BiLSTM using custom vocab."""
        import re
        tokens = re.findall(r"\b\w+\b|[^\s\w]", text.lower())
        ids = [self._vocab.get(t, self._unk_id) for t in tokens]

        # CRITICAL: ensure at least 1 real token — all-zero mask causes NaN
        # in attention softmax (softmax(-inf,...) = NaN)
        if len(ids) == 0:
            ids = [self._unk_id]

        # Truncate / pad
        if len(ids) > self.max_length:
            ids = ids[:self.max_length]
        
        mask = [1] * len(ids)
        pad_len = self.max_length - len(ids)
        ids += [self._pad_id] * pad_len
        mask += [0] * pad_len

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
        )

    def __getitem__(self, idx: int) -> dict:
        text = str(self._texts[idx])
        bilstm_ids, bilstm_mask = self._tokenize(text)

        return {
            # Cached frozen features
            "clip_image_features": self._clip_image[idx],  # (512,)
            "clip_text_features": self._clip_text[idx],    # (512,)
            "roberta_features": self._roberta[idx],        # (768,)

            # BiLSTM inputs (tokenized at runtime — it's trainable)
            "bilstm_ids": bilstm_ids,      # (max_length,)
            "bilstm_mask": bilstm_mask,    # (max_length,)

            # Labels
            "dark_humor": torch.tensor(self._dark_humor[idx], dtype=torch.long),
            "target": torch.tensor(self._target[idx], dtype=torch.long),
            "intensity": torch.tensor(self._intensity[idx], dtype=torch.long),
            "risk_score": torch.tensor(self._risk_score[idx], dtype=torch.float32),

            # Tier weight (for loss weighting)
            "tier_weight": torch.tensor(self._tier_weights[idx], dtype=torch.float32),
        }

    def get_sample_weights(self) -> torch.Tensor:
        """Compute per-sample weights for WeightedRandomSampler (tier + class balance)."""
        # Class balance (dark_humor: 0 vs 1)
        class_counts = np.bincount(self._dark_humor, minlength=2).astype(np.float32)
        total = class_counts.sum()
        class_weights = total / (2.0 * class_counts)
        per_sample_class_weight = class_weights[self._dark_humor]

        # Combine tier + class weights
        combined = self._tier_weights * per_sample_class_weight
        return torch.from_numpy(combined).float()

    def get_class_distribution(self) -> dict:
        """Get label distribution stats."""
        return {
            "dark_humor": {
                0: int((self._dark_humor == 0).sum()),
                1: int((self._dark_humor == 1).sum()),
            },
            "n_samples": self.n_samples,
            "dark_pct": float((self._dark_humor == 1).sum() / self.n_samples * 100),
        }


def create_cached_dataloaders(
    batch_size: int = 64,
    num_workers: int = 2,
    max_length: int = 128,
) -> dict:
    """
    Create DataLoaders for train/val/test using cached features.
    
    Train uses WeightedRandomSampler for class balance.
    Val/Test use sequential loading.
    """
    loaders = {}

    for split in ["train", "val", "test"]:
        ds = CachedFeatureDataset(split=split, max_length=max_length)

        if split == "train":
            weights = ds.get_sample_weights()
            sampler = WeightedRandomSampler(
                weights=weights,
                num_samples=len(ds),
                replacement=True,
            )
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, sampler=sampler,
                num_workers=num_workers, pin_memory=True, drop_last=True,
                persistent_workers=(num_workers > 0),
            )
        else:
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=True,
                persistent_workers=(num_workers > 0),
            )

        dist = ds.get_class_distribution()
        print(f"  {split}: {dist['n_samples']:,} samples, "
              f"{dist['dark_pct']:.1f}% dark humor")

    return loaders


# ─── Quick test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== CachedFeatureDataset Test ===\n")
    
    # Test single dataset
    ds = CachedFeatureDataset(split="val")
    sample = ds[0]
    
    print("\nSample keys and shapes:")
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.shape} {v.dtype}")
        else:
            print(f"  {k}: {v}")

    # Test DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    print("\nBatch shapes:")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.shape}")
    
    print("\n✓ CachedFeatureDataset working")
