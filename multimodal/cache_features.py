"""
Phase 2, Step 2.5 — Feature Caching Script
=============================================
Pre-computes frozen encoder features (CLIP image, CLIP text, RoBERTa)
and saves them to disk. This way training only runs the BiLSTM + Fusion
(~2 min/epoch instead of ~30 min/epoch).

Produces one .pt file per split containing:
    {
        "clip_image_features": (N, 512) float32
        "clip_text_features":  (N, 512) float32
        "roberta_features":    (N, 768) float32
    }

Run on Colab T4 for GPU acceleration:
    python -m multimodal.cache_features --device cuda --batch-size 64

Run on local CPU (slower):
    python -m multimodal.cache_features --device cpu --batch-size 16

Output:
    data/feature_cache/clip_image_train.pt
    data/feature_cache/clip_text_train.pt  
    data/feature_cache/roberta_train.pt
    (same for val, test)
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

BASE = Path(__file__).resolve().parent.parent  # final_project/
CACHE_DIR = BASE / "data" / "feature_cache"


def cache_features(
    split: str,
    device: str = "cpu",
    batch_size: int = 32,
    num_workers: int = 0,
    image_root: str = None,
):
    """
    Cache frozen encoder features for a given split.
    """
    from multimodal.dataset import MultimodalMemeDataset, meme_collate_fn
    from multimodal.models.clip_encoder import CLIPEncoder
    from multimodal.models.roberta_encoder import RoBERTaEncoder

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Check if already cached
    paths = {
        "clip_image": CACHE_DIR / f"clip_image_{split}.pt",
        "clip_text": CACHE_DIR / f"clip_text_{split}.pt",
        "roberta": CACHE_DIR / f"roberta_{split}.pt",
    }
    all_exist = all(p.exists() for p in paths.values())
    if all_exist:
        print(f"[Cache] All features for {split} already cached. Skipping.")
        print(f"  Paths: {[str(p) for p in paths.values()]}")
        return

    print(f"\n{'='*60}")
    print(f"  Caching features for: {split}")
    print(f"  Device: {device}, Batch size: {batch_size}")
    print(f"{'='*60}")

    # Load dataset
    dataset = MultimodalMemeDataset(split=split, max_length=128, image_root=image_root)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=meme_collate_fn,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    N = len(dataset)
    n_batches = len(loader)

    # Initialize encoders
    print(f"\nLoading CLIP encoder...")
    clip_encoder = CLIPEncoder(device=device)
    print(f"Loading RoBERTa encoder...")
    roberta_encoder = RoBERTaEncoder(device=device)

    # Pre-allocate tensors
    clip_image_all = torch.zeros(N, 512)
    clip_text_all = torch.zeros(N, 512)
    roberta_all = torch.zeros(N, 768)

    print(f"\nProcessing {N:,} samples in {n_batches:,} batches...")
    t0 = time.time()

    idx = 0
    for i, batch in enumerate(loader):
        B = batch["image"].shape[0]

        # CLIP image
        clip_img = clip_encoder.encode_image(batch["image"])  # (B, 512)
        clip_image_all[idx:idx + B] = clip_img.cpu()

        # CLIP text
        texts = batch["clip_text"]
        clip_txt = clip_encoder.encode_text(texts)  # (B, 512)
        clip_text_all[idx:idx + B] = clip_txt.cpu()

        # RoBERTa
        roberta_out = roberta_encoder.encode(batch["roberta_text"])  # (B, 768)
        roberta_all[idx:idx + B] = roberta_out.cpu()

        idx += B

        if (i + 1) % 50 == 0 or (i + 1) == n_batches:
            elapsed = time.time() - t0
            rate = idx / elapsed
            eta = (N - idx) / rate if rate > 0 else 0
            print(f"  [{i+1}/{n_batches}] {idx:,}/{N:,} samples | "
                  f"{rate:.0f} samples/s | ETA: {eta/60:.1f} min")

    elapsed = time.time() - t0
    print(f"\nEncoding complete in {elapsed/60:.1f} minutes ({N/elapsed:.0f} samples/s)")

    # Save
    print(f"\nSaving to {CACHE_DIR}/...")
    torch.save(clip_image_all, paths["clip_image"])
    torch.save(clip_text_all, paths["clip_text"])
    torch.save(roberta_all, paths["roberta"])

    for name, path in paths.items():
        size_mb = path.stat().st_size / 1024 / 1024
        print(f"  {name}: {path.name} ({size_mb:.1f} MB)")

    # Cleanup
    del clip_encoder, roberta_encoder
    torch.cuda.empty_cache() if device == "cuda" else None

    return paths


def verify_cache(split: str):
    """Verify cached features are loadable and have correct shapes."""
    from multimodal.dataset import MultimodalMemeDataset

    dataset = MultimodalMemeDataset(split=split, max_length=128)
    N = len(dataset)

    paths = {
        "clip_image": CACHE_DIR / f"clip_image_{split}.pt",
        "clip_text": CACHE_DIR / f"clip_text_{split}.pt",
        "roberta": CACHE_DIR / f"roberta_{split}.pt",
    }

    expected_shapes = {
        "clip_image": (N, 512),
        "clip_text": (N, 512),
        "roberta": (N, 768),
    }

    all_ok = True
    for name, path in paths.items():
        if not path.exists():
            print(f"  [MISSING] {name}: {path}")
            all_ok = False
            continue

        tensor = torch.load(path, map_location="cpu", weights_only=True)
        expected = expected_shapes[name]
        ok = tuple(tensor.shape) == expected
        status = "OK" if ok else "MISMATCH"
        print(f"  [{status}] {name}: {tensor.shape} "
              f"(expected {expected}), dtype={tensor.dtype}")
        all_ok &= ok

    return all_ok


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Cache frozen encoder features")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                        help="Device for encoding (default: cpu)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                        help="Splits to cache (default: all)")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader workers (default: 0)")
    parser.add_argument("--verify", action="store_true",
                        help="Verify cached features only (no encoding)")
    parser.add_argument("--force", action="store_true",
                        help="Force re-cache even if files exist")
    parser.add_argument("--image-root", type=str, default=None,
                        help="Root folder for images (prepended to CSV filenames)")
    args = parser.parse_args()

    if args.verify:
        print("=== Verifying cached features ===\n")
        for split in args.splits:
            print(f"\n{split}:")
            verify_cache(split)
        return 0

    if args.force:
        # Delete existing cache files
        for split in args.splits:
            for prefix in ["clip_image", "clip_text", "roberta"]:
                path = CACHE_DIR / f"{prefix}_{split}.pt"
                if path.exists():
                    path.unlink()
                    print(f"  Deleted {path.name}")

    for split in args.splits:
        cache_features(
            split=split,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            image_root=args.image_root,
        )

    # Verify all
    print(f"\n{'='*60}")
    print("  Verification")
    print(f"{'='*60}")
    all_ok = True
    for split in args.splits:
        print(f"\n{split}:")
        all_ok &= verify_cache(split)

    if all_ok:
        print("\nAll features cached and verified successfully!")
    else:
        print("\nSome features failed verification!")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
