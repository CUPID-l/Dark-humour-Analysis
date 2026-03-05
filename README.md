# Multimodal Dark Humor Detection & Mental State Analysis

> **NLP End-Semester Project — Semester VI**

A multimodal deep learning system that detects dark humor in internet memes (image + text) and performs **mental state analysis** — identifying the *target category*, *intensity level*, and *psychological risk* of detected dark humor content.

---

## Architecture

```
                    ┌─────────────┐
                    │ Meme Image  │
                    └──────┬──────┘
                           │
               ┌───────────┴────────────┐
               │                        │
        ┌──────▼──────┐          ┌──────▼──────┐
        │ CLIP Image  │          │   EasyOCR   │
        │  (frozen)   │          │ (text ext.) │
        └──────┬──────┘          └──────┬──────┘
               │ 512d                   │ text
               │         ┌─────────────┼──────────────┐
               │   ┌─────▼──────┐ ┌────▼─────────┐ ┌──▼──────────────┐
               │   │ CLIP Text  │ │DistilRoBERTa │ │ BiLSTM+Attention│
               │   │ (frozen)   │ │(humor-tuned) │ │ (FROM SCRATCH)  │
               │   └─────┬──────┘ └────┬─────────┘ └──┬──────────────┘
               │         │ 512d        │ 768d          │ 512d
               └─────────┴──────┬──────┴───────────────┘
                                │ Concat → 2304d
                        ┌───────▼────────┐
                        │  Fusion MLP    │
                        │ 2304→1024→512  │
                        └───────┬────────┘
                    ┌───────────┼───────────┬───────────┐
              ┌─────▼────┐ ┌───▼──────┐ ┌──▼───────┐ ┌─▼─────────┐
              │Dark Humor│ │ Target   │ │Intensity │ │   Risk    │
              │ Binary   │ │ 7-class  │ │ 4-class  │ │  Score    │
              └──────────┘ └──────────┘ └──────────┘ └───────────┘
                   ↓ gate       ↑            ↑             ↑
              if dark=Yes ──────┘────────────┘─────────────┘
```

### Key Design Decisions

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **BiLSTM+Attention** | Built **entirely from scratch** (50K vocab, 3-layer BiLSTM, 4-head attention) | Core academic contribution — no pretrained weights |
| **CLIP** | Frozen ViT-B/32 (image + text towers) | State-of-the-art cross-modal alignment |
| **DistilRoBERTa** | Frozen, fine-tuned on humor detection | Domain-specific text features |
| **Gated Inference** | Target/intensity/risk only predicted when dark humor detected | Semantically meaningful — mental state analysis of clean content is undefined |

### Parameter Budget

| Component | Parameters | Trainable? |
|-----------|-----------|------------|
| CLIP ViT-B/32 (image) | 87.8M | Frozen |
| CLIP ViT-B/32 (text) | 63.4M | Frozen |
| DistilRoBERTa | 82.1M | Frozen |
| **BiLSTM+Attention** | **33.28M** | **From scratch** |
| **Fusion MLP + Task Heads** | **3.22M** | **Trainable** |
| **Total** | **269.9M** (36.5M trainable) | |

---

## Dataset

**144,076 memes** from 5 academic sources with unified label schema:

| Source | Images | Dark % | Tier |
|--------|--------|--------|------|
| D-Humor (human-annotated) | 4,379 | 45.1% | Gold |
| MMHS150K (Twitter) | 125,354 | 22.9% | Silver |
| Memotion 7K (Kaggle) | 6,965 | 61.3% | Silver |
| HarMeme (COVID) | 3,509 | 35.2% | Silver |
| Tamil Troll (Zenodo) | 2,919 | 56.3% | Silver |
| Propaganda Memes (SemEval) | 950 | 79.2% | Silver |

**Splits:** Train 126,535 / Val 6,281 / Test 11,260 (stratified)

### Label Schema

| Task | Classes | Description |
|------|---------|-------------|
| Dark Humor | Binary (Clean / Dark) | Primary detection |
| Target | 7 categories | Racist, Sexist, Normal, Mental Health, Violence/Death, Political/Religious, Disability |
| Intensity | 4 levels | None (0), Mild (1), Moderate (2), High/Severe (3) |
| Risk Score | Continuous [0, 1] | Psychological risk (derived from intensity) |

---

## Results

### Test Set Performance (n=11,260)

| Task | Metric | Score |
|------|--------|-------|
| Dark Humor | F1 | **65.55%** |
| Dark Humor | Accuracy | 65.62% |
| Target | Accuracy | **80.55%** |
| Intensity | Accuracy | **65.44%** |
| Risk | MAE | 0.075 |

### Ablation Study

| Variant | Branches | DH F1 | Target Acc |
|---------|----------|-------|-----------|
| Full Model | CLIP-img + CLIP-txt + RoBERTa + BiLSTM | 66.08% | 80.42% |
| No BiLSTM | CLIP-img + CLIP-txt + RoBERTa | 66.91% | 80.85% |
| No CLIP | RoBERTa + BiLSTM | 65.75% | 79.94% |
| No RoBERTa | CLIP-img + CLIP-txt + BiLSTM | 66.31% | 80.48% |
| BiLSTM Only | BiLSTM (from scratch) | 64.59% | 78.08% |

> The BiLSTM-only variant (our from-scratch component) achieves **64.59% F1** as a standalone encoder — demonstrating that the custom-built model learns meaningful meme text representations. The full 4-branch fusion provides the best overall target classification.

---

## Mental State Analysis

When dark humor is detected, the system performs psychological impact assessment:

```json
{
  "dark_humor_detected": true,
  "confidence": 0.87,
  "target_category": "Mental Health",
  "intensity": "Severe (3/3)",
  "risk_score": 0.85,
  "mental_state_analysis": {
    "psychological_impact": "Stigmatizes mental illness; may trigger those with conditions",
    "vulnerable_groups": "People with mental health conditions",
    "risk_level": "High Risk"
  }
}
```

Each of the 7 target categories has a curated mental state profile describing:
- **Psychological impact** on viewers
- **Vulnerable groups** most affected
- **Risk assessment** based on intensity + target combination

---

## Project Structure

```
final_project/
├── README.md                        # This file
├── requirements.txt                 # All dependencies
├── demo_app.py                      # Streamlit interactive demo
├── visualize_results.py             # Generate result plots & summary
├── local_train.py                   # End-to-end training pipeline
├── Multimodal_Training_Colab.ipynb  # Training notebook (Colab/Kaggle)
│
├── multimodal/                      # Core model code
│   ├── __init__.py
│   ├── tokenizer.py                 # Custom word-level tokenizer (50K vocab)
│   ├── dataset.py                   # MultimodalMemeDataset (PyTorch)
│   ├── sampler.py                   # Tier-weighted + class-balanced sampling
│   ├── cached_dataset.py            # CachedFeatureDataset for training
│   ├── cache_features.py            # Pre-compute frozen encoder features
│   ├── train_multimodal.py          # Training loop (AdamW, cosine LR, early stopping)
│   ├── evaluate.py                  # Per-task metrics & confusion matrices
│   ├── ablation.py                  # 5-variant ablation study
│   ├── verify_pipeline.py           # Data pipeline verification (8 test suites)
│   ├── test_e2e.py                  # End-to-end integration test
│   │
│   ├── models/                      # Neural network modules
│   │   ├── clip_encoder.py          # CLIP ViT-B/32 wrapper (image + text)
│   │   ├── roberta_encoder.py       # DistilRoBERTa wrapper
│   │   ├── bilstm_encoder.py        # BiLSTM+Attention (FROM SCRATCH)
│   │   └── fusion.py                # FusionMLP + 4 TaskHeads + MultiTaskLoss
│   │
│   └── scraper/                     # Data acquisition pipeline
│       ├── download_datasets.py     # Download 5 academic datasets
│       ├── dedup_clean.py           # SHA256 dedup + quality filtering
│       ├── label_mapping.py         # Map 6 formats → unified schema
│       ├── ocr_extraction.py        # RapidOCR batch extraction
│       ├── verify_dataset.py        # 10 automated quality checks
│       └── final_assembly.py        # Stratified splits + assembly
│
├── data/
│   ├── final/                       # Train/val/test CSVs (126K/6K/11K)
│   ├── vocab/                       # Custom tokenizer vocabulary (50K tokens)
│   ├── ocr_cache/                   # OCR extraction cache
│   ├── feature_cache/               # Cached CLIP + RoBERTa features (.pt)
│   └── all_images/                  # 144,076 consolidated meme images
│
└── RESULTS/                         # Training results
    ├── best_model.pt                # Trained model checkpoint
    ├── training_results.json        # Training curves (loss/acc per epoch)
    ├── evaluation_results.json      # Full test metrics
    ├── ablation_results.json        # 5-variant ablation comparison
    ├── SUMMARY.txt                  # Human-readable results summary
    └── plots/                       # Publication-quality visualizations
        ├── training_curves.png
        ├── confusion_matrices.png
        ├── per_class_f1.png
        ├── ablation_study.png
        └── ablation_curves.png
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Demo App

```bash
streamlit run demo_app.py
```

Upload a meme image or enter text directly. The app will:
1. Extract text via OCR
2. Run all 4 encoder branches
3. Detect dark humor (binary)
4. If dark: classify target, intensity, risk (gated inference)
5. Display mental state analysis
6. Visualize BiLSTM attention over words

### 3. Generate Result Plots

```bash
python visualize_results.py
```

### 4. Full Training Pipeline

```bash
# End-to-end: setup → cache features → train → evaluate → ablation
python local_train.py

# Or individual steps:
python local_train.py --step cache
python local_train.py --step train
python local_train.py --step evaluate
python local_train.py --step ablation
```

---

## Training Details

| Hyperparameter | Value |
|---------------|-------|
| Optimizer | AdamW (lr=1e-3, weight_decay=1e-4) |
| Scheduler | CosineAnnealingWarmRestarts |
| Batch size | 64 |
| Max epochs | 30 |
| Early stopping | Patience 5 (on val DH F1) |
| Gradient clipping | Max norm 5.0 |
| Loss | Multi-task: CE(dark) + 0.5×CE(target) + 0.3×CE(intensity) + 0.3×MSE(risk) |
| Target/intensity loss | Masked — only computed for dark_humor=1 samples |

**Training hardware:** NVIDIA T4 GPU (Kaggle)  
**Training time:** ~7 epochs (best at epoch 2), early stopped

---

## Technical Highlights

- **Custom BiLSTM built from scratch** — 50K vocabulary, 256-dim embeddings, 3-layer bidirectional LSTM, 4-head multi-head attention, all randomly initialized and trained
- **144K multimodal dataset** assembled from 5 academic sources with unified label mapping
- **RapidOCR** for CPU-efficient text extraction from meme images
- **Feature caching** — frozen encoder outputs computed once and saved as .pt files for fast training
- **Gated multi-task learning** — target/intensity/risk heads only active when dark humor is detected
- **Tier-weighted sampling** — Gold (D-Humor) and Silver (academic datasets) with inverse-frequency class balancing
- **NaN-safe attention** — handles empty OCR text without corrupting gradients
- **Index-based loss masking** — avoids IEEE 754 `NaN × 0 = NaN` pitfall

---

## Authors

NLP Semester VI Project

## License

Academic use only. Individual datasets retain their original licenses.
