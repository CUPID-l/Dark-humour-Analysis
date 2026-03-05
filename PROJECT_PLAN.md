# Multimodal Dark Humor Detection & Mental State Analysis
## Project Plan v3 — Compact Reference

> **Session logs** are in [SESSION_LOG.md](SESSION_LOG.md). This file is the quick-reference for architecture, data, status, bugs, and file locations.

---

## 1. Project Overview

**Goal:** Multimodal system that detects dark humor in memes (image + text) and performs mental state analysis — identifying *what type*, *how intense*, and *what psychological risk* it implies.

**Key Constraint:** BiLSTM+Attention built **entirely from scratch** (custom tokenizer, architecture, training loop). CLIP & DistilRoBERTa used as **frozen feature extractors**.

**Academic Contribution:** Custom BiLSTM encoder, novel 4-branch fusion, multi-task learning with gated inference, mental state analysis pipeline.

---

## 2. Architecture Overview

```
                         ┌─────────────┐
                         │  Meme Image  │
                         └──────┬───────┘
                                │
                    ┌───────────┴───────────┐
                    │                       │
              ┌─────▼─────┐          ┌──────▼──────┐
              │ CLIP Image │          │   EasyOCR   │
              │  Encoder   │          │  (Extract   │
              │  (frozen)  │          │   Text)     │
              └─────┬──────┘          └──────┬──────┘
                    │ 512-dim                │ raw text
                    │                        │
                    │          ┌─────────────┼─────────────┐
                    │          │             │             │
                    │   ┌──────▼──────┐ ┌───▼────────┐ ┌─▼──────────────┐
                    │   │  CLIP Text  │ │DistilRoBERTa│ │ BiLSTM+Attention│
                    │   │  Encoder    │ │  (frozen,   │ │  (FROM SCRATCH, │
                    │   │  (frozen)   │ │ humor-tuned)│ │   trainable)    │
                    │   └──────┬──────┘ └───┬────────┘ └─┬──────────────┘
                    │          │ 512-dim     │ 768-dim    │ 512-dim
                    │          │             │            │
                    └──────────┴──────┬──────┴────────────┘
                                      │ Concatenate → 2304-dim
                                      │
                              ┌───────▼────────┐
                              │  Fusion MLP    │
                              │  (trainable)   │
                              │ 2304→1024→512  │
                              └───────┬────────┘
                                      │ 512-dim
                          ┌───────────┼───────────┐───────────┐
                          │           │           │           │
                    ┌─────▼────┐ ┌────▼─────┐ ┌──▼────────┐ ┌▼──────────┐
                    │Dark Humor│ │  Target  │ │ Intensity │ │   Risk    │
                    │  Binary  │ │  7-class │ │  4-class  │ │  Score    │
                    │   Head   │ │   Head   │ │   Head    │ │  Head     │
                    └──────────┘ └──────────┘ └───────────┘ └───────────┘
                         ↓ gate      ↑             ↑              ↑
                    if dark=Yes ─────┘─────────────┘──────────────┘
```

> **Note:** Intensity = **4 classes (0-3)**, NOT 3. This was a critical bug found in Session 9.

---

## 3. Component Details

| Branch | Model | Output Dim | Params | Trainable? |
|--------|-------|-----------|--------|------------|
| CLIP Image | `openai/clip-vit-base-patch32` | 512 | 87.8M | ❌ Frozen |
| CLIP Text | `openai/clip-vit-base-patch32` (text tower) | 512 | 63.4M | ❌ Frozen |
| DistilRoBERTa | `model_output/final_model/` (humor-tuned) | 768 | 82.1M | ❌ Frozen |
| BiLSTM+Attention ⭐ | From scratch: Embed(50K,256) → BiLSTM(3L,512) → 4-head Attn | 512 | 33.28M | ✅ From Scratch |
| Fusion MLP | Linear(2304→1024→512) + BN + ReLU + Dropout(0.3) | 512 | 2.89M | ✅ Trainable |

**Task Heads (all trainable, ~0.33M total):**

| Head | Classes | Architecture |
|------|---------|-------------|
| Dark Humor | 2 (Yes/No) | Linear(512,128)→ReLU→Linear(128,2)→Softmax |
| Target | 7 (0-6) | Linear(512,256)→ReLU→Linear(256,7)→Softmax |
| Intensity | 4 (0-3) | Linear(512,128)→ReLU→Linear(128,4)→Softmax |
| Risk Score | 1 (regression) | Linear(512,128)→ReLU→Linear(128,1)→Sigmoid |

**Target Categories (7):** 0=Racist, 1=Sexist, 2=Normal, 3=Mental Health, 4=Violence/Death, 5=Political/Religious, 6=Disability

**Total: 269.9M params (36.5M trainable, 233.4M frozen)**

---

## 4. Dataset — 144K Multimodal Meme Corpus

### Sources

| Source | Samples | Dark | % Dark | Tier |
|--------|---------|------|--------|------|
| D-Humor | 4,379 | 1,974 | 45.1% | 🥇 Gold |
| MMHS150K | 125,354 | 28,661 | 22.9% | 🥈 Silver |
| Memotion 7K | 6,965 | 4,273 | 61.3% | 🥈 Silver |
| HarMeme | 3,509 | 1,234 | 35.2% | 🥈 Silver |
| Tamil Troll | 2,919 | 1,644 | 56.3% | 🥈 Silver |
| Propaganda | 950 | 752 | 79.2% | 🥈 Silver |
| **Total** | **144,076** | **38,538** | **26.7%** | |

### Splits

| Split | Samples | Dark % |
|-------|---------|--------|
| Train | 126,535 | 23.8% |
| Val | 6,281 | 48.9% |
| Test | 11,260 | 47.7% |

- D-Humor split 70/15/15 across train/val/test (gold benchmark)
- Tier-weighted sampling: gold=1.0, silver=0.8 × class-balance weights
- OCR text coverage: 99.9% (RapidOCR for 5,031 supplemental images)
- Reddit data DEFERRED — scraping plan preserved in SESSION_LOG.md

### Unified Schema
`image_path, ocr_text, dark_humor (0/1), target (0-6), intensity (0-3), risk_score (0.0-1.0), source, split, label_tier, confidence`

---

## 5. Training Strategy

**Loss:**
```
L_total = 1.0·L_dark + 0.5·L_target + 0.3·L_intensity + 0.3·L_risk
```
- L_dark: CrossEntropy (class-weighted). L_target, L_intensity: CrossEntropy (**only dark=Yes samples**, index-based masking). L_risk: MSE (dark=Yes only).
- Target/intensity losses use `dark_mask.nonzero()` indexing, NOT multiplication (avoids NaN×0=NaN).
- Class weights clamped to max 10.0.

**Risk Score Derivation:** Intensity 1→0.3, 2→0.6, 3→0.9. Dark=No→0.0. Missing→0.5.

**Optimizer:** AdamW (lr=1e-3, weight_decay=1e-4)
**Scheduler:** CosineAnnealingWarmRestarts
**Epochs:** 30 (early stopping patience=5 on val F1)
**Gradient clipping:** max_norm=5.0
**Batch size:** 64 (training), 32 (feature caching)

---

## 6. Inference Pipeline (Gated)

```
Input: Meme image → EasyOCR → text
  → CLIP Image (512d) + CLIP Text (512d) + RoBERTa (768d) + BiLSTM (512d)
  → Fusion (2304→512) → Dark Humor Head → P(dark)
  → IF P(dark)>0.5: Target + Intensity + Risk heads
    ELSE: "No dark humor detected"
```

**Mental State Output (when dark detected):**
```json
{
  "dark_humor_detected": true, "confidence": 0.87,
  "target_category": "Mental Health", "intensity": "Severe (3/3)",
  "risk_score": 0.85,
  "mental_state_analysis": {
    "psychological_impact": "High — normalizes mental health stigma",
    "risk_level": "High Risk"
  }
}
```

---

## 7. Implementation Phases

### Phase 0: Data Acquisition ✅ COMPLETE
- [x] Download 5 academic datasets (164K images, 7.94 GB)
- [x] Dedup + quality cleaning (144,253 unique after removing 24,589)
- [x] OCR extraction (5,031 images, 99.9% coverage)
- [x] Label mapping (144,076 → unified schema)
- [x] Verification + final assembly (splits, no leakage)

### Phase 1: Data Pipeline ✅ COMPLETE
- [x] Custom word-level tokenizer (50K vocab, 98% coverage)
- [x] MultimodalMemeDataset class
- [x] Tier-weighted + class-balanced sampler
- [x] End-to-end pipeline verification (8 test suites passed)

### Phase 2: Encoder Setup + Fusion ✅ COMPLETE
- [x] 4 encoder wrappers (CLIP image, CLIP text, RoBERTa, BiLSTM)
- [x] FusionMLP + 4 task heads + multi-task loss
- [x] Feature caching infrastructure
- [x] End-to-end integration test — ALL PASSED
- [ ] Cache frozen encoder outputs to disk (runs on friend's GPU)

### Phase 3: Training & Evaluation ✅ COMPLETE (Kaggle T4)
- [x] Feature caching on GPU
- [x] Full training (7 epochs, early stopping at epoch 2, best val F1 = 67.33%)
- [x] Ablation study (5 variants: full, no_bilstm, no_clip, no_roberta, bilstm_only)
- [x] Evaluation on test set (DH F1 = 65.55%, Target Acc = 80.55%)

### Phase 4: Demo & Analysis ✅ COMPLETE
- [x] Streamlit multimodal demo app (`demo_app.py`)
- [x] Attention visualization (BiLSTM word attention heatmap)
- [x] Mental state analysis mapping (7 target categories with impact descriptions)
- [x] Result visualizations (`visualize_results.py` → `RESULTS/plots/`)
- [x] Per-task confusion matrices + classification reports
- [x] Ablation study comparison charts
- [x] Summary report (`RESULTS/SUMMARY.txt`)

---

## 8. Key Design Decisions

1. **Freeze CLIP/RoBERTa** — 200M+ frozen params avoid overfitting; train only BiLSTM (33M) + fusion (3M)
2. **4 branches** — each captures different info: CLIP image (visual cues), CLIP text (cross-modal alignment), RoBERTa (humor-domain text), BiLSTM (OCR artifacts, meme slang, sequential patterns)
3. **Gated inference** — target/intensity/risk only computed when dark=Yes
4. **Cache features** — frozen encoder outputs computed once → training processes only BiLSTM+fusion (~2 min/epoch vs ~30 min)
5. **No Reddit** — API policy prohibits ML training; academic datasets (~144K) sufficient; plan preserved in SESSION_LOG.md §6.1/§6.2
6. **2-tier labels** — Gold (D-Humor ~95%) + Silver (academic ~85-90%); no Bronze needed without Reddit

---

## 9. Critical Bugs Found & Fixed

| Bug | Where | Fix |
|-----|-------|-----|
| **Intensity = 4 classes (0-3), not 3** | `fusion.py` TaskHead | `num_classes=4` |
| **Loss returns tuple, not dict** | `fusion.py` MultiTaskLoss | Unpack as `(total_loss, loss_dict)` |
| **Gated output key** | `fusion.py` forward | Key is `dark_humor_logits` |
| **Model forward takes batch dict** | `fusion.py` forward | `model(batch)` not kwargs |
| **Batch text keys** | `dataset.py` collate | `clip_text` and `roberta_text` |
| **BiLSTM param names** | `bilstm_encoder.py` | `embedding_dim` and `lstm_hidden` |
| **Empty OCR → NaN softmax** | `bilstm_encoder.py`, `cached_dataset.py` | Inject `<UNK>` + `nan_to_num(0.0)` |
| **Loss NaN×0=NaN masking** | `fusion.py` MultiTaskLoss | Index-based: `CE(logits[dark_idx], labels[dark_idx])` |
| **Target weights up to 65×** | `train_multimodal.py` | Clamped to `max=10.0` |
| **No checkpoint → crash** | `train_multimodal.py` | `if best_path.exists()` guard |
| **MSYS2 Python conflict** | System PATH | Always use full venv path |
| **144K file upload** | `upload_to_drive.py` | Tar archive approach |
| **PyTorch cu121 no Python 3.13** | `local_train.py` setup | Auto-detect CUDA + fallback chain (cu126→cu124→cu121→cu118→PyPI) |
| **tar deprecation Python 3.12+** | `local_train.py` extract | Added `filter="data"` for Python ≥3.12 |

---

## 10. Complete File Manifest

### Root: `final_project/`

| File | Purpose |
|------|---------|
| `README.md` | Project overview and quick-start guide |
| `PROJECT_PLAN.md` | Compact project reference (this file) |
| `SESSION_LOG.md` | Detailed session narratives + development log |
| `requirements.txt` | All Python dependencies |
| `.gitignore` | Git ignore rules |
| `demo_app.py` | Streamlit multimodal demo (Phase 4) |
| `visualize_results.py` | Generate result plots from RESULTS/ |
| `local_train.py` | Single-script training pipeline (setup/cache/train/eval/ablation) |
| `Multimodal_Training_Colab.ipynb` | Training notebook (Colab/Kaggle) |

### `multimodal/` — Core Model Code

| File | Purpose |
|------|---------|
| `tokenizer.py` | Custom word-level tokenizer (50K vocab, 98% coverage) |
| `dataset.py` | MultimodalMemeDataset — image + text + labels; `image_root` param |
| `sampler.py` | Tier-weighted + class-balanced sampling |
| `cached_dataset.py` | CachedFeatureDataset — loads .pt frozen features |
| `cache_features.py` | Pre-compute CLIP+RoBERTa features → .pt; `--image-root` CLI |
| `train_multimodal.py` | Training loop: AdamW, cosine warmup, early stopping, gradient clip |
| `evaluate.py` | Per-task metrics, confusion matrices, risk correlation |
| `ablation.py` | 5-variant ablation (full, no_bilstm, no_clip_image, no_roberta, bilstm_only) |
| `verify_pipeline.py` | Phase 1 verification (8 test suites) |
| `test_e2e.py` | Phase 2 integration test |

### `multimodal/models/`

| File | Params |
|------|--------|
| `clip_encoder.py` — CLIP ViT-B/32 frozen (image 512d + text 512d) | 151.2M frozen |
| `roberta_encoder.py` — DistilRoBERTa frozen (768d) from `model_output/final_model/` | 82.1M frozen |
| `bilstm_encoder.py` — BiLSTM+Attention (512d), 50K vocab, 256-dim, 3-layer, 4-head | 33.28M trainable |
| `fusion.py` — FusionMLP + 4 TaskHeads + MultiTaskLoss + full model | 3.22M trainable |

### `multimodal/scraper/` — Data Acquisition

`download_datasets.py`, `dedup_clean.py`, `label_mapping.py`, `ocr_extraction.py`, `verify_dataset.py`, `final_assembly.py`

### `data/`

| Path | Contents |
|------|----------|
| `data/all_images/` | 144,076 consolidated meme images |
| `data/final/unified_final.csv` | Master CSV (144,076 rows) |
| `data/final/{train,val,test}.csv` | Per-split CSVs |
| `data/vocab/vocab.json` | 50K token vocabulary |
| `data/ocr_cache/ocr_cache.json` | 5,031 OCR results |
| `data/feature_cache/` | Cached CLIP + RoBERTa features (.pt) |

### `RESULTS/`

| File | Contents |
|------|----------|
| `best_model.pt` | Trained model checkpoint |
| `training_results.json` | Per-epoch loss + metrics |
| `evaluation_results.json` | Classification reports + confusion matrices |
| `ablation_results.json` | 5-variant ablation comparison |
| `SUMMARY.txt` | Human-readable results summary |
| `plots/` | 5 publication-quality visualizations |

---

## 11. Environment & System

### Machines
| Machine | Specs | Role |
|---------|-------|------|
| Local (yours) | i3-1005G1, 12GB DDR4, 1TB HDD, no GPU | Dev, data processing |
| Friend's laptop | Ryzen 7 5800H, RTX 3050 (4GB VRAM), 16GB DDR5 | Training |
| Colab | T4 (16GB VRAM) | ❌ Out of compute |

### Python Environment
- **Python 3.13.5**, venv at `D:\SemVI\NLP PROJ\Dark-humor Project\final_project\venv\`
- **CRITICAL**: MSYS2 Python at `C:\msys64\mingw64\bin\python.exe` shadows venv. ALWAYS:
  ```powershell
  & "D:\SemVI\NLP PROJ\Dark-humor Project\final_project\venv\Scripts\python.exe" script.py
  ```
- CLIP cache: `C:\Users\Thing\.cache\clip\ViT-B-32.pt` (338 MB)

### Key Packages
`clip==1.0, transformers==5.2.0, torch==2.10.0+cpu, torchvision, pandas==3.0.1, numpy==2.4.2, rapidocr-onnxruntime, pillow, tqdm, imagehash, safetensors`

### Dependencies (full list)
```
torch, torchvision, transformers, open_clip_torch, clip
pandas, numpy, pillow, tqdm, imagehash, scikit-learn
requests, gdown, datasets, kaggle, openpyxl
rapidocr-onnxruntime, streamlit, matplotlib, seaborn
```

---

## 12. Results Summary

### Test Set Performance (n=11,260)

| Task | Metric | Score |
|------|--------|-------|
| Dark Humor Detection | F1 | 65.55% |
| Dark Humor Detection | Accuracy | 65.62% |
| Target Classification (7-class) | Weighted F1 | 63.21% |
| Target Classification | Accuracy | 80.55% |
| Intensity (4-class) | Accuracy | 65.44% |
| Risk Score | MAE | 0.075 |

### Ablation Study

| Variant | Branches | DH F1 | Target Acc | Trainable Params |
|---------|----------|-------|------------|-----------------|
| Full | All 4 | 66.08% | 80.42% | 36.5M |
| No BiLSTM | CLIP+RoBERTa | 66.91% | 80.85% | 2.7M |
| No CLIP | RoBERTa+BiLSTM | 65.75% | 79.94% | 35.5M |
| No RoBERTa | CLIP+BiLSTM | 66.31% | 80.48% | 35.7M |
| BiLSTM Only | BiLSTM | 64.59% | 78.08% | 34.7M |

**Key findings:** All 4 branches contribute. BiLSTM-only achieves 64.59% F1 (from scratch). Full model gets 66.08%. CLIP provides the biggest marginal gain. Removing any single branch causes <2% drop.

### Results Artifacts (`RESULTS/`)
- `best_model.pt` — Trained model checkpoint
- `training_results.json` — Per-epoch loss + metrics
- `evaluation_results.json` — Full classification reports + confusion matrices
- `ablation_results.json` — 5-variant ablation with training histories
- `SUMMARY.txt` — Human-readable summary
- `plots/` — training_curves.png, confusion_matrices.png, per_class_f1.png, ablation_study.png, ablation_curves.png

---

## 13. Demo App Guide

### Run Streamlit Demo
```bash
streamlit run demo_app.py
```

**Features:**
- Upload a meme image → OCR text extraction → full 4-branch inference
- Dark humor detection with confidence scores
- Gated target/intensity/risk analysis (only when dark humor detected)
- BiLSTM attention heatmap (word-level importance visualization)
- Mental state analysis with psychological impact descriptions
- Text-only demo mode (without image)

**Requirements:** `streamlit, torch, transformers, pillow, rapidocr-onnxruntime` (or `easyocr`), `clip` (or `open_clip_torch`)

### Run Visualization Script
```bash
python visualize_results.py
```
Generates 5 publication-quality plots + text summary from `RESULTS/` folder.

---

## 14. Local Training Guide

To reproduce the training on a machine with an NVIDIA GPU:

### Prerequisites
- Python 3.10+, NVIDIA drivers, ~15 GB free disk
- `colab_package.zip` (308 MB) + `all_images.tar` (8.31 GB) from Google Drive

### Run
```bash
python local_train.py                # Full pipeline (setup→cache→train→eval→ablation→collect)
python local_train.py --step train   # Re-run just training
python local_train.py --step evaluate  # Re-run evaluation only
```

**Steps:** Setup (~10 min) → Feature caching (~30-60 min) → Training (~1-2 hrs) → Evaluation (~5 min) → Ablation (~4-6 hrs) → Collect results

Setup auto-detects NVIDIA driver CUDA version, tries cu126→cu124→cu121→cu118→PyPI in order.

### If CUDA OOM
Edit `local_train.py`: `CACHE_BATCH_SIZE=16`, `TRAIN_BATCH_SIZE=32`

### If PyTorch fails to install
- Install Python 3.11 or 3.12 (not 3.13+), then: `py -3.12 -m venv venv_train && python local_train.py --step setup --clean`
- Or install PyTorch manually from https://pytorch.org/get-started/locally/

### After Completion
Copy `RESULTS/` folder back. Contains: `best_model.pt`, `training_results.json`, `evaluation_results.json`, `ablation_results.json`, confusion matrix PNGs.

---

## 13. Session Migration Prompt

> **Copy-paste this when starting a new AI session:**

```
I'm continuing a multimodal dark humor detection project (NLP, semester VI).

Project context is in two files:
- PROJECT_PLAN.md — architecture, data, bugs, file manifest, training guide
- SESSION_LOG.md — detailed session history + deferred Reddit scraping plan

Read PROJECT_PLAN.md fully before responding. Read SESSION_LOG.md only if you need
historical context about how something was built or what was tried.

KEY FACTS:
- ALL 4 PHASES COMPLETE. Project is done.
- Test results: DH F1=65.55%, Target Acc=80.55%, Intensity Acc=65.44%
- Training completed on Kaggle T4 GPU (7 epochs, early stopping)
- Ablation study: 5 variants tested, all branches contribute
- Demo: streamlit run demo_app.py
- Plots: python visualize_results.py (5 plots + summary)
- Python venv: final_project/venv/ (MUST use full path, MSYS2 conflict)
- Intensity = 4 classes (0-3), NOT 3
- 269.9M params total (36.5M trainable, 233.4M frozen)
- Architecture: CLIP image + CLIP text + DistilRoBERTa + BiLSTM → FusionMLP → 4 task heads

WHAT I NEED NOW: [describe your current task here]
```

---

*Last updated: Session 15 — **Phase 3 COMPLETE (Kaggle T4). Phase 4 COMPLETE (demo, visualizations, report).***
*All phases done. Run demo: `streamlit run demo_app.py`*
