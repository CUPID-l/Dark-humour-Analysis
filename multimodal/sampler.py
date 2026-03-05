"""
Phase 1, Step 1.3 — Tier-Weighted Sampler & DataLoader Factory
===============================================================
Creates DataLoaders with proper sampling strategies:
  - Train: WeightedRandomSampler (tier weight * class balance weight)
  - Val/Test: Sequential (no shuffling, no weighting)

Usage:
    from multimodal.sampler import create_dataloaders
    loaders = create_dataloaders(batch_size=32, num_workers=2)
    train_loader = loaders["train"]
    val_loader = loaders["val"]
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from multimodal.dataset import MultimodalMemeDataset, meme_collate_fn


def create_sampler(dataset: MultimodalMemeDataset) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler that jointly handles:
    1. Tier quality weighting (gold=1.0, silver=0.8)
    2. Class imbalance correction (inverse freq for dark_humor 0/1)
    
    The sampler draws len(dataset) samples per epoch with replacement,
    so each epoch sees ~63% of unique samples (1 - 1/e).
    Dark humor samples are upsampled ~3x to match clean sample mass.
    """
    weights = dataset.get_sample_weights()
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(dataset),
        replacement=True,
    )


def create_dataloaders(
    batch_size: int = 32,
    num_workers: int = 0,
    max_length: int = 128,
    pin_memory: bool = False,
    prefetch_factor: int = None,
) -> dict[str, DataLoader]:
    """
    Create train/val/test DataLoaders with proper sampling.
    
    Args:
        batch_size: Batch size for all loaders.
        num_workers: DataLoader workers (0 for Windows compatibility).
        max_length: Max sequence length for BiLSTM tokenizer.
        pin_memory: Pin memory for GPU transfer (set True on Colab).
        prefetch_factor: Prefetch batches per worker.
        
    Returns:
        Dict with "train", "val", "test" DataLoader instances.
    """
    loaders = {}

    for split in ["train", "val", "test"]:
        dataset = MultimodalMemeDataset(split=split, max_length=max_length)

        if split == "train":
            sampler = create_sampler(dataset)
            shuffle = False  # sampler handles ordering
        else:
            sampler = None
            shuffle = False  # val/test are always sequential

        extra_kwargs = {}
        if num_workers > 0 and prefetch_factor is not None:
            extra_kwargs["prefetch_factor"] = prefetch_factor

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=meme_collate_fn,
            pin_memory=pin_memory,
            drop_last=(split == "train"),  # drop incomplete final batch for train
            **extra_kwargs,
        )

        n_batches = len(loaders[split])
        print(f"[Sampler] {split}: {len(dataset):,} samples, "
              f"{n_batches:,} batches @ bs={batch_size}"
              f"{' (weighted sampler)' if sampler else ''}")

    return loaders


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time
    from collections import Counter

    print("=== DataLoader Factory Test ===\n")
    loaders = create_dataloaders(batch_size=32, num_workers=0, max_length=128)

    # Check train sampler rebalancing by counting dark_humor in first 10 batches
    print("\n--- Train sampler class distribution (first 10 batches = 320 samples) ---")
    counts = Counter()
    t0 = time.time()
    for i, batch in enumerate(loaders["train"]):
        labels = batch["dark_humor"].tolist()
        counts.update(labels)
        if i >= 9:
            break
    elapsed = time.time() - t0

    total = sum(counts.values())
    for label in sorted(counts.keys()):
        pct = counts[label] / total * 100
        print(f"  dark_humor={label}: {counts[label]} ({pct:.1f}%)")
    print(f"  Time for 10 batches: {elapsed:.1f}s")

    # Check val loader shapes
    print("\n--- Val loader first batch ---")
    batch = next(iter(loaders["val"]))
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:>15}: {v.shape}")
        elif isinstance(v, list):
            print(f"  {k:>15}: list[{len(v)}]")

    print("\nDone.")
