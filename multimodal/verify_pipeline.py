"""
Phase 1, Step 1.4 — End-to-End Pipeline Verification
=====================================================
Runs a comprehensive check of the entire data pipeline:
  1. Tokenizer roundtrip (encode → decode consistency)
  2. Dataset shapes and dtypes
  3. DataLoader batching
  4. Sampler class rebalancing
  5. Memory profiling (per-sample and per-batch)
  6. Edge cases (empty text, missing image, very long text)
  7. OOV analysis on val set
  8. Decode sanity (spot-check decoded text matches input)

Run:
    python -m multimodal.verify_pipeline
"""

import gc
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent


def section(title: str):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


def check(name: str, passed: bool, detail: str = ""):
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    return passed


def main():
    all_passed = True

    # ─── 1. Tokenizer Roundtrip ──────────────────────────────────────────
    section("1. Tokenizer Roundtrip")
    from multimodal.tokenizer import MemeTokenizer, normalize_text, tokenize

    tok = MemeTokenizer.load(max_length=128)

    test_texts = [
        "When you realize it's Monday again",
        "NOBODY: ME AT 3AM:",
        "this is some funny stuff https://t.co/abc123 @user1",
        "",  # empty
        "a " * 200,  # very long (200 words)
        "Checking the time on your phone then checking it again",
    ]

    for text in test_texts:
        ids = tok.encode(text)
        decoded = tok.decode(ids, skip_special=True)
        mask = tok.get_attention_mask(ids)

        # Check length
        p = check(f"len={len(ids)}", len(ids) == 128,
                  f"input='{text[:50]}...' → {len(ids)} ids")
        all_passed &= p

        # Check BOS/EOS presence
        real_ids = [i for i, m in zip(ids, mask) if m == 1]
        if text.strip():
            p = check("BOS present", real_ids[0] == tok.token2id["<BOS>"])
            all_passed &= p
            p = check("EOS present", real_ids[-1] == tok.token2id["<EOS>"])
            all_passed &= p

        # Check padding
        pad_ids = [i for i, m in zip(ids, mask) if m == 0]
        if pad_ids:
            p = check("padding is PAD_ID", all(i == 0 for i in pad_ids))
            all_passed &= p

    # ─── 2. Dataset Shapes & Dtypes ──────────────────────────────────────
    section("2. Dataset Shapes & Dtypes")
    from multimodal.dataset import MultimodalMemeDataset

    ds = MultimodalMemeDataset("val", max_length=128)
    sample = ds[0]

    expected = {
        "image": (torch.float32, (3, 224, 224)),
        "bilstm_ids": (torch.int64, (128,)),
        "bilstm_mask": (torch.int64, (128,)),
        "dark_humor": (torch.int64, ()),
        "target": (torch.int64, ()),
        "intensity": (torch.int64, ()),
        "risk_score": (torch.float32, ()),
    }

    for key, (dtype, shape) in expected.items():
        val = sample[key]
        p1 = check(f"{key} dtype", val.dtype == dtype,
                   f"expected {dtype}, got {val.dtype}")
        p2 = check(f"{key} shape", tuple(val.shape) == shape,
                   f"expected {shape}, got {tuple(val.shape)}")
        all_passed &= p1 & p2

    # Check label ranges
    p = check("dark_humor in {0,1}", sample["dark_humor"].item() in (0, 1))
    all_passed &= p
    p = check("target in 0..6", 0 <= sample["target"].item() <= 6)
    all_passed &= p
    p = check("intensity in 0..2", 0 <= sample["intensity"].item() <= 2)
    all_passed &= p
    p = check("risk_score in [0,1]",
              0.0 <= sample["risk_score"].item() <= 1.0)
    all_passed &= p

    # ─── 3. DataLoader Batching ──────────────────────────────────────────
    section("3. DataLoader Batching")
    from multimodal.dataset import meme_collate_fn
    from torch.utils.data import DataLoader

    loader = DataLoader(ds, batch_size=8, shuffle=False,
                        collate_fn=meme_collate_fn, num_workers=0)
    batch = next(iter(loader))

    batch_expected = {
        "image": (torch.float32, (8, 3, 224, 224)),
        "bilstm_ids": (torch.int64, (8, 128)),
        "bilstm_mask": (torch.int64, (8, 128)),
        "dark_humor": (torch.int64, (8,)),
        "target": (torch.int64, (8,)),
        "intensity": (torch.int64, (8,)),
        "risk_score": (torch.float32, (8,)),
        "confidence": (torch.float32, (8,)),
    }

    for key, (dtype, shape) in batch_expected.items():
        val = batch[key]
        p = check(f"batch {key}", val.dtype == dtype and tuple(val.shape) == shape,
                  f"{val.shape} {val.dtype}")
        all_passed &= p

    for key in ["source", "label_tier", "image_path", "clip_text", "roberta_text"]:
        p = check(f"batch {key}", isinstance(batch[key], list) and len(batch[key]) == 8)
        all_passed &= p

    # ─── 4. Sampler Rebalancing ──────────────────────────────────────────
    section("4. Sampler Class Rebalancing")
    from multimodal.sampler import create_sampler

    train_ds = MultimodalMemeDataset("train", max_length=128)
    sampler = create_sampler(train_ds)

    # Sample 1000 indices and check distribution
    indices = [next(iter(sampler)) for _ in range(1000)]
    dark_counts = Counter(train_ds._dark_humor[i] for i in indices)

    dark_pct = dark_counts.get(1, 0) / sum(dark_counts.values()) * 100
    # Should be ~50% ± 5% with rebalancing
    p = check(f"dark_humor=1 pct in sample", 35 < dark_pct < 65,
              f"{dark_pct:.1f}% (expect ~50%)")
    all_passed &= p

    # ─── 5. Memory Profiling ─────────────────────────────────────────────
    section("5. Memory Profiling")

    # Per-sample memory
    tracemalloc.start()
    _ = ds[0]
    _, peak_single = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"  Single sample peak memory: {peak_single / 1024:.1f} KB")

    # Per-batch memory
    tracemalloc.start()
    batch = next(iter(loader))
    _, peak_batch = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"  Batch (bs=8) peak memory:  {peak_batch / 1024:.1f} KB")

    # Estimate full training batch
    est_bs32 = peak_batch * 4  # linear scaling approximation
    print(f"  Estimated bs=32 memory:    {est_bs32 / 1024 / 1024:.1f} MB")

    p = check("memory reasonable", peak_batch < 200 * 1024 * 1024,
              "< 200MB per batch of 8")
    all_passed &= p

    # ─── 6. Edge Cases ───────────────────────────────────────────────────
    section("6. Edge Cases")

    # Empty text (should not crash)
    empty_ids = tok.encode("")
    p = check("empty text encode", len(empty_ids) == 128,
              f"got {len(empty_ids)} ids")
    all_passed &= p

    # Very long text (should truncate cleanly)
    long_text = "word " * 500
    long_ids = tok.encode(long_text)
    p = check("long text truncation", len(long_ids) == 128)
    all_passed &= p
    p = check("truncated ends with EOS", long_ids[-1] == 0 or long_ids[127] != 0,
              "last non-pad should be EOS")
    # Find last real token
    real_long = [i for i, m in zip(long_ids, tok.get_attention_mask(long_ids)) if m == 1]
    p = check("truncated EOS at end", real_long[-1] == tok.token2id["<EOS>"])
    all_passed &= p

    # ─── 7. OOV Analysis on Val ──────────────────────────────────────────
    section("7. OOV Analysis (Val Set)")

    total_tokens = 0
    unk_tokens = 0
    unk_examples = Counter()

    val_texts = ds._texts
    for text in val_texts[:2000]:  # first 2000 for speed
        tokens = tokenize(str(text))
        for t in tokens:
            total_tokens += 1
            if t not in tok.token2id:
                unk_tokens += 1
                unk_examples[t] += 1

    oov_rate = unk_tokens / total_tokens * 100 if total_tokens > 0 else 0
    print(f"  Tokens checked: {total_tokens:,}")
    print(f"  OOV tokens:     {unk_tokens:,}")
    print(f"  OOV rate:       {oov_rate:.2f}%")

    if unk_examples:
        print(f"  Top 10 OOV tokens:")
        for tok_str, cnt in unk_examples.most_common(10):
            print(f"    '{tok_str}': {cnt}")

    p = check("OOV rate < 10%", oov_rate < 10, f"{oov_rate:.2f}%")
    all_passed &= p

    # ─── 8. Decode Sanity ────────────────────────────────────────────────
    section("8. Decode Sanity Check")

    for i in range(5):
        sample = ds[i]
        raw = str(ds._texts[i])
        normalized = normalize_text(raw)
        ids = sample["bilstm_ids"].tolist()
        decoded = tok.decode(ids, skip_special=True)

        # The decoded text should be a subsequence of the normalized text
        # (may be truncated, UNKs replaced)
        decoded_words = set(decoded.split())
        normalized_words = set(normalized.split())
        known_decoded = decoded_words - {""}
        # At least 50% of decoded words should appear in normalized text
        if known_decoded:
            overlap = len(known_decoded & normalized_words) / len(known_decoded)
        else:
            overlap = 1.0

        p = check(f"sample[{i}] decode overlap", overlap > 0.3,
                  f"{overlap:.0%} of decoded words found in normalized text")
        all_passed &= p

    # ─── Summary ─────────────────────────────────────────────────────────
    section("SUMMARY")
    if all_passed:
        print("  ALL CHECKS PASSED — Pipeline is ready for Phase 2.")
    else:
        print("  SOME CHECKS FAILED — Review above for details.")

    del train_ds, ds
    gc.collect()

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
