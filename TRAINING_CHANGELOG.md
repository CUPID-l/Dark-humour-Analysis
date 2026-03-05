# Training Changelog & Rationale
## Multimodal Dark Humor Detection

This document tracks all training iterations, what was changed, why, and the results. Useful for explaining decisions to the professor.

---

## Baseline: V1 — Original Training

**Config:** LR=2e-4, weight_decay=0.01, CosineAnnealing, batch_size=64, epochs=30, patience=5  
**Platform:** Kaggle T4 (single GPU)

| Metric | Value |
|--------|-------|
| Best Epoch | 2 / 30 |
| Val F1 | 67.33% |
| Test DH F1 | 65.55% |
| Test DH Accuracy | 65.62% |
| Dark Recall | 68.55% |
| **Clean Recall** | **62.95%** |
| Target Accuracy | 80.55% |
| Risk MAE | 0.075 |

**Key Observation:** Best epoch = 2 out of 30 → **massive overfitting**. The model memorizes the training set almost instantly because:
1. Frozen encoder features (CLIP + RoBERTa) are already very discriminative
2. The trainable fusion MLP (2304→1024→512) is a simple function on top of these features
3. LR=2e-4 is too high for this "easy" optimization landscape

---

## V2 — Regularization Attempt (Focal Loss + Asymmetric Dropout)

**What changed:**
| Change | Old → New | Rationale |
|--------|-----------|-----------|
| Learning Rate | 2e-4 → 5e-5 | Lower LR to slow convergence |
| Focal Loss | None → γ=2.0 | Focus on hard examples (misclassified memes) |
| Label Smoothing | 0 → 0.05 | Prevent overconfident predictions |
| LR Warmup | None → 2 epochs | Gradual LR ramp via LinearLR (start_factor=0.01) |
| Modality Dropout | Uniform 0.15 → Asymmetric [0.12, 0.12, 0.30, 0.10] | Force non-RoBERTa branches to contribute (ablation showed RoBERTa carries 90%+ signal) |
| Weight Decay | 0.01 → 0.02 | Slightly stronger L2 regularization |
| Aux Branch Weight | 0.3 → 0.4 | Stronger per-branch supervision |
| DataParallel | No → Yes (2×T4) | Use both available GPUs |
| Batch Size | 64 → 128 | Larger effective batch with 2 GPUs |

**New Code Added:**
- `FocalCrossEntropyLoss` class in `fusion.py` — computes (1-p_t)^γ × CE per sample
- `ModalityDropout` updated with `branch_probs` parameter for asymmetric per-branch drop rates
- `MultiTaskLoss` updated with `focal_gamma` and `label_smoothing` parameters
- `train_multimodal.py` updated with: DataParallel (raw_model pattern), LinearLR warmup + SequentialLR, new CLI args
- `BranchAuxHead` — per-branch auxiliary classifiers to force each modality to learn

**Results:**

| Metric | V1 | V2 | Delta |
|--------|----|----|-------|
| Best Epoch | 2 | **2** | same |
| Val F1 | 67.33% | 67.44% | +0.1% |
| Test DH F1 | 65.55% | 65.75% | +0.2% |
| Dark Recall | 68.55% | 73.52% | +5.0% |
| **Clean Recall** | **62.95%** | **54.30%** | **-8.7%** |
| Target Accuracy | 80.55% | 73.09% | -7.5% |

**What went wrong:**
1. **Best epoch still 2** → LR=5e-5 was not low enough to prevent instant memorization
2. **Clean recall dropped badly** → Focal loss (γ=2.0) biased the model toward predicting "dark humor" on borderline cases. The (1-p_t)^γ weighting amplified dark humor examples while suppressing clean ones.
3. **Dark recall increased** → at the expense of precision and clean recall. The model became "trigger-happy" for dark humor.

**Lesson:** Focal loss is designed for *extreme* class imbalance (e.g., 1:100 in object detection). Our dataset is roughly balanced (48% dark, 52% clean), so focal loss is counterproductive.

---

## V3 — Ultra-Low LR + Heavy Regularization (Current)

**Core insight:** With pre-computed frozen features, the fusion MLP is essentially a shallow classifier on 2304-dim embeddings. It converges in 1-2 epochs with any "normal" LR. We need a **10x lower LR** to force gradual learning across many epochs.

**What changed from V2:**
| Change | V2 → V3 | Rationale |
|--------|---------|-----------|
| Learning Rate | 5e-5 → **5e-6 to 1e-5** | 10x lower; force model to learn slowly over 20+ epochs instead of memorizing in 2 |
| **Focal Loss** | **γ=2.0 → REMOVED (γ=0)** | Proved harmful — biased toward dark predictions, killed clean recall |
| Weight Decay | 0.02 → **0.05–0.08** | Heavy L2 regularization to prevent overfitting |
| Warmup | 2 epochs → **3–4 epochs** | Longer warmup with ultra-low LR; gradual ramp from 0.01×base to base |
| Patience | 10 → **15** | Give slow LR enough time to converge |
| Epochs | 40 → **50** | More room for gradual improvement |
| Asymmetric Dropout | RoBERTa p=0.30 → **p=0.20–0.25** | Previous was too aggressive; caused instability |
| Batch Size | 128 → **256** | Better utilization of both T4 GPUs (128 per GPU) |
| Label Smoothing | 0.05 → **0.03–0.05** | Keep gentle smoothing |

**HP Search Configs (3 configs × 10 epochs → pick best):**

| Config | LR | WD | Warmup | Dropout (RoBERTa) | Label Smooth |
|--------|----|----|--------|-------------------|--------------|
| slow_learner | 5e-6 | 0.05 | 3 | 0.22 | 0.05 |
| regularized | 1e-5 | 0.08 | 3 | 0.25 | 0.03 |
| gentle | 8e-6 | 0.06 | 4 | 0.20 | 0.04 |

**Success criterion:** Best epoch should move from 2 → 8+ (meaning the regularization is working and the model is learning gradually).

**Expected outcomes:**
- Clean recall back to 63%+ (restore V1 level by removing focal loss)
- DH F1 ≥ 66% (slight improvement from better regularization)
- Best epoch > 5 (proving overfitting is reduced)

---

## Architecture Changes Summary (Across All Versions)

### New Components Added to Codebase

1. **`FocalCrossEntropyLoss`** (fusion.py)
   - Formula: loss = (1 - p_t)^γ × CE(logits, targets)
   - When γ=0: falls back to standard CrossEntropyLoss
   - Supports label_smoothing parameter
   - Returns per-sample loss (compatible with tier weights)

2. **Asymmetric `ModalityDropout`** (fusion.py)
   - New `branch_probs` parameter: list of 4 per-branch drop probabilities
   - Example: `[0.10, 0.10, 0.22, 0.08]` = CLIP_img, CLIP_txt, RoBERTa, BiLSTM
   - Backward compatible: when `branch_probs=None`, uses uniform `p` for all branches

3. **`BranchAuxHead`** (fusion.py)
   - Per-branch auxiliary binary classifier (dark humor yes/no)
   - Forces each modality encoder to independently carry discriminative signal
   - 4 heads: CLIP_img, CLIP_txt, RoBERTa, BiLSTM
   - Loss weighted by `aux_weight` parameter

4. **LR Warmup** (train_multimodal.py)
   - `LinearLR(start_factor=0.01)` for N warmup epochs
   - Then `CosineAnnealingWarmRestarts` for remaining epochs
   - Combined via `SequentialLR` with milestone at warmup boundary

5. **DataParallel Support** (train_multimodal.py)
   - Auto-detects `torch.cuda.device_count() > 1`
   - Uses `raw_model` pattern: keeps unwrapped reference for checkpoint save/load
   - `model` (DataParallel wrapped) used for `forward()`, `train()`, `eval()`
   - `raw_model` used for `state_dict()`, `load_state_dict()`, `trainable_parameters()`

### New CLI Arguments (train_multimodal.py)
```
--warmup-epochs N       Linear LR warmup epochs (default: 2)
--focal-gamma F         Focal loss gamma, 0 = standard CE (default: 0.0)
--label-smoothing F     Label smoothing epsilon (default: 0.0)
--branch-drop-probs F F F F   Per-branch dropout: clip_img clip_txt roberta bilstm
```

---

## Why DataParallel Shows Uneven GPU Usage

With cached features, the trainable model is small (~36M params). DataParallel splits each batch across 2 GPUs, but the overhead of copying tensors between GPUs can exceed the computation time. GPU 0 (master) always shows higher utilization because it handles:
- Scattering inputs to GPU 1
- Gathering outputs from GPU 1
- Loss computation (on GPU 0)
- Parameter updates (on GPU 0)

GPU 1 only runs the forward pass on its half of the batch, which is very fast for a 2-layer MLP. This is **expected behavior** — both GPUs ARE being used, but GPU 1 has less work. Using batch_size=256 (128 per GPU) helps balance utilization somewhat.

For truly balanced multi-GPU training, `DistributedDataParallel` (DDP) would be better, but requires process spawning which is complex in Kaggle notebooks.

---

## File Changes Reference

| File | Lines Changed | What |
|------|--------------|------|
| `multimodal/models/fusion.py` | ~60 lines added/modified | FocalCrossEntropyLoss class, asymmetric ModalityDropout, branch_drop_probs support, focal_gamma/label_smoothing in MultiTaskLoss |
| `multimodal/train_multimodal.py` | ~40 lines added/modified | DataParallel (raw_model), warmup scheduler, new CLI args, trainable_params param |
| `kaggle_train_v2.py` | New file ~700 lines | Kaggle orchestration: setup → cache → HP search → train → evaluate → ablation → collect |
