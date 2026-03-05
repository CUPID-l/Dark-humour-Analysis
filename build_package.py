"""
Build colab_package.zip for Kaggle upload.
Run from final_project directory:
    python build_package.py
"""

import zipfile
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent  # final_project/
OUTPUT = BASE / "colab_package.zip"

# Files to include (relative to BASE)
INCLUDE = [
    # Kaggle script
    "kaggle_train_v2.py",
    "kaggle_train_v4.py",
    
    # Core training source code
    "multimodal/__init__.py",
    "multimodal/ablation.py",
    "multimodal/cache_features.py",
    "multimodal/cached_dataset.py",
    "multimodal/dataset.py",
    "multimodal/evaluate.py",
    "multimodal/sampler.py",
    "multimodal/tokenizer.py",
    "multimodal/train_multimodal.py",
    "multimodal/models/__init__.py",
    "multimodal/models/bilstm_encoder.py",
    "multimodal/models/clip_encoder.py",
    "multimodal/models/fusion.py",
    "multimodal/models/roberta_encoder.py",
    
    # Data (CSVs + vocab)
    "data/final/final_train.csv",
    "data/final/final_val.csv",
    "data/final/final_test.csv",
    "data/vocab/vocab.json",
    "data/vocab/vocab_meta.json",
    
    # Humor-tuned DistilRoBERTa
    "model_output/final_model/config.json",
    "model_output/final_model/merges.txt",
    "model_output/final_model/model.safetensors",
    "model_output/final_model/special_tokens_map.json",
    "model_output/final_model/tokenizer.json",
    "model_output/final_model/tokenizer_config.json",
    "model_output/final_model/vocab.json",
]


def main():
    missing = [f for f in INCLUDE if not (BASE / f).exists()]
    if missing:
        print("MISSING FILES:")
        for f in missing:
            print(f"  {f}")
        return

    if OUTPUT.exists():
        OUTPUT.unlink()

    total = 0
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE:
            full = BASE / rel
            zf.write(full, rel)
            sz = full.stat().st_size
            total += sz
            print(f"  {rel:55s} {sz/1024/1024:>8.2f} MB")

    print(f"\n  Total uncompressed: {total/1024/1024:.1f} MB")
    print(f"  Zip size:           {OUTPUT.stat().st_size/1024/1024:.1f} MB")
    print(f"  Output:             {OUTPUT}")
    print(f"\n  Upload this zip + all_images folder to Kaggle as a Dataset.")


if __name__ == "__main__":
    main()
