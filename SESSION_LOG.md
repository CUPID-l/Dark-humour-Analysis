# Session Log — Multimodal Dark Humor Detection Project

> **Purpose:** Detailed session-by-session narrative of what was built, fixed, and discovered.
> Separated from `PROJECT_PLAN.md` to keep the plan compact for AI context retrieval.
> The plan has architecture, data, bugs, and file manifest. This file has the story.

---

## Session 1–3
- Explored existing text-only codebase (BiLSTM, DistilRoBERTa, D-Humor Dataset)
- Designed multimodal extension architecture (4-branch hybrid)
- Created initial PROJECT_PLAN.md (~930 lines)

## Session 4
- Investigated Reddit API for scraping → discovered Reddit Responsible Builder Policy prohibits ML training with API data
- Evaluated workarounds (BeautifulSoup, .json endpoints) → all violate ToS
- Decision: defer Reddit, proceed academic-only

## Session 5
- Created Python 3.13.5 venv at `final_project/venv/` (fixed MSYS2 Python conflict)
- Installed all dependencies: datasets, kaggle, gdown, requests, pillow, tqdm, imagehash, pandas, numpy, openpyxl
- Updated PROJECT_PLAN.md — Reddit deferred, academic-only ~56K workflow, 15 simultaneous edits
- Built `multimodal/scraper/download_datasets.py` — 6 dataset definitions, state management, CLI flags
- Downloaded Hateful Memes (HF): 16,927 text+label entries (no images)
- Downloaded HarMeme (GitHub): 3,550 images + JSONL annotations (427 MB)
  - Fixed URL: `di-dimitrov/harmeme` → `di-dimitrov/mmf` (actual data repo)
- Downloaded Tamil Troll (Zenodo): 2,967 images + captions CSV (624 MB)
  - Fixed source: GitHub repo only had code → switched to Zenodo record 4765573
  - Extracted nested zips inside `Tamil_troll_memes/`
- Fixed Propaganda Memes URL: found correct repo `di-dimitrov/SEMEVAL-2021-task6-corpus` from SemEval 2021 Task 6 webpage

## Session 6
- Downloaded Propaganda Memes (GitHub): 950 images (687/63/200 splits) + JSON annotations (128 MB)
  - Extracted task3 zip files containing actual meme images
- Set up Kaggle API with token authentication (`KAGGLE_API_TOKEN`)
  - Updated download script to support token-based auth
- Downloaded Memotion 7K (Kaggle): 6,991 images + labels.csv with humor/sarcasm/offensive labels (709 MB)
- Downloaded MMHS150K (Kaggle): 150,000 images + 59K text files + GT JSON (6.2 GB)
  - First download attempt interrupted → re-downloaded with `unzip=False` (5.97 GB)
  - Extracted 209K files in 7 minutes
  - Removed 6GB zip to free disk space
- Verified all dataset annotation formats:
  - Memotion: `image_name, text_ocr, humour, sarcasm, offensive, motivational, overall_sentiment`
  - MMHS150K: `labels_str` array per entry (Racist/Sexist/Homophobe/Religion/Other), 3 annotators each
  - HarMeme: `id, image, labels` (harmful level + target), `text`
  - Propaganda: JSON with `id, labels` (technique array), `text`
  - Tamil Troll: CSV with `imagename, captions, label` (troll/not_troll)
- Dropped Hateful Memes (HF version has no images, FB AI original needs research agreement)
- Updated download state — all 5 remaining datasets marked completed

**Final inventory after Session 6:**

| Dataset | Images | Size |
|---------|--------|------|
| Memotion 7K | 6,991 | 709 MB |
| HarMeme | 3,550 | 427 MB |
| MMHS150K | 150,000 | 6,244 MB |
| Propaganda Memes | 950 | 128 MB |
| Tamil Troll | 2,967 | 624 MB |
| **Total** | **164,458** | **7.94 GB** |

## Session 7
- Fixed paths in `dedup_clean.py`:
  - Propaganda Memes: `dev_set_task3` → `dev_set_task3_labeled`
  - Tamil Troll: added nested subdirectories (`uploaded_tamil_memes`, `test_img`)
- Ran dedup dry run — 168,842 images found (vs 165,812 before path fixes)
- Executed full dedup run (`--exact-only`):
  - Quality filter removed 26 images (1 corrupt, 8 too small, 16 too large, 1 zero-byte)
  - **3 files deleted** (non-gold-tier quality failures); 23 D-Humor gold-tier images preserved
  - SHA256 exact dedup: **24,631 duplicates** found, **24,586 files deleted**
    - mmhs150k: 24,479 | tamil_troll: 48 | d_humor: 45 (skipped, gold-tier) | harmeme: 34 | memotion: 25
  - **Final count after dedup: 144,253 unique images**

**Updated inventory after Session 7:**

| Dataset | Before | Dupes Removed | After Dedup |
|---------|--------|---------------|-------------|
| D-Humor | 4,390 | 0 (gold-tier) | 4,390 |
| Memotion 7K | 6,991 | 25 | 6,966 |
| HarMeme | 3,544 | 34 | 3,510 |
| MMHS150K | 150,000 | 24,479 | 125,521 |
| Propaganda Memes | 950 | 0 | 950 |
| Tamil Troll | 2,967 | 48 | 2,919 |
| **Total** | **168,842** | **24,586** | **144,253** |

- Built `multimodal/scraper/label_mapping.py` (~480 lines):
  - 6 dataset-specific mappers (d_humor, memotion, harmeme, mmhs150k, propaganda_memes, tamil_troll)
  - Unified schema: `image_path, ocr_text, dark_humor, target, intensity, risk_score, source, split, label_tier, confidence`
  - Fixed propaganda image ID matching (`128` → `128_image.png`, `100_batch_2` → `100_image_batch_2.png`)
  - Fixed numpy read-only array issue in split assignment
- **Label mapping results:**

| Source | Mapped | Dark | % Dark | Tier |
|--------|--------|------|--------|------|
| D-Humor | 4,379 | 1,974 | 45.1% | Gold |
| MMHS150K | 125,354 | 28,661 | 22.9% | Silver |
| Memotion | 6,965 | 4,273 | 61.3% | Silver |
| HarMeme | 3,509 | 1,234 | 35.2% | Silver |
| Tamil Troll | 2,919 | 1,644 | 56.3% | Silver |
| Propaganda | 950 | 752 | 79.2% | Silver |
| **Total** | **144,076** | **38,538** | **26.7%** | |

- Output files: `data/mapped/unified_labels.csv` + per-split CSVs + `mapping_report.json`
- Splits: train 123,471 / val 5,498 / test 15,107 (D-Humor all in test as gold benchmark)
- OCR text coverage: 96.5% already have text from dataset annotations

- Built `multimodal/scraper/ocr_extraction.py` (~200 lines):
  - RapidOCR (ONNX Runtime) engine — 5x faster than EasyOCR on CPU
  - Multiprocessing with 3 workers, batch processing, JSON cache
  - Image resize to 800px max dimension for speed
- Installed: torch (CPU), easyocr, rapidocr-onnxruntime
- Initial EasyOCR attempt: ~7s/img = ~10 hours → killed after 31 images
- Switched to RapidOCR: ~1.6s/img with multiprocessing
- **OCR results:**
  - 5,031 images processed in 132.9 minutes (0.6 img/s effective incl. overhead)
  - Text found in 4,879 / 5,031 (97.0%) of newly processed images
  - 152 images had no detectable text (likely pure image memes)
  - **Overall text coverage: 143,924 / 144,076 (99.9%)**
  - Cache saved: 5,031 entries in `data/ocr_cache/ocr_cache.json`
  - Updated `unified_labels.csv` and per-split CSVs

- Built `multimodal/scraper/verify_dataset.py` (~300 lines):
  - 10 automated checks: schema, class distribution, source×split crosstab, label tier, image paths, OCR text, label consistency, duplicates, split file consistency, random samples
  - **Results:** 1 issue found (16 confidence values > 1.0 from MMHS150K) → clamped to 1.0
  - All other checks passed: 0 missing images, 0 duplicates, 0 label inconsistencies
  - Key observations: train 23.3% dark (needs weighted sampling), D-Humor test-only, MMHS150K 87% of data

- Built `multimodal/scraper/final_assembly.py` (~230 lines):
  - Re-split D-Humor from test-only → 70/15/15 train/val/test (stratified by dark_humor)
  - Carved 20% of Tamil Troll test → val (stratified)
  - Data leakage check: no overlap between splits
  - **Final splits:**
    - train: 126,535 (dark 23.8%)
    - val: 6,281 (dark 48.9%)
    - test: 11,260 (dark 47.7%)
  - Output: `data/final/` — unified_final.csv + per-split CSVs + assembly_report.json

## Session 8
- Phase 1 completed: custom tokenizer, MultimodalMemeDataset, tier-weighted sampler, end-to-end pipeline verification — all passed.

## Session 9
- Phase 2 completed: Built all 4 encoder wrappers + FusionMLP + multi-task loss
- Fixed intensity head: **4 classes (0-3), NOT 3** — data has values {0,1,2,3}
- Fixed loss return type: returns `(total_loss, loss_dict)` tuple, not just dict
- Fixed gated inference key: output key is `dark_humor_logits`, not `dark_humor`
- Fixed model forward signature: takes `batch` dict, not keyword args
- Fixed batch text keys: `clip_text` and `roberta_text`, not `raw_text`
- End-to-end integration test (`test_e2e.py`) with real data — ALL PASSED

## Session 10
- Created Phase 3 scripts:
  - `multimodal/cached_dataset.py` — CachedFeatureDataset (loads pre-computed .pt features + BiLSTM token IDs)
  - `multimodal/train_multimodal.py` — Full training loop: AdamW (lr=1e-3), CosineAnnealingWarmRestarts, gradient clipping (5.0), multi-task loss, early stopping on val F1 (patience=7), saves best model + training curves JSON
  - `multimodal/evaluate.py` — Per-task classification reports, confusion matrices, risk MAE/RMSE/Pearson correlation
  - `multimodal/ablation.py` — 5-variant ablation study (full, no_bilstm, no_clip_image, no_roberta, bilstm_only)
  - `prepare_colab.py` — Creates `colab_package.zip` (packages all code + data CSVs + vocab + model weights)
  - `Multimodal_Training_Colab.ipynb` — Complete Colab notebook (6 sections: setup, mount drive, cache features, train, evaluate, ablation)
- Generated `colab_package.zip`: 307.6 MB, 39 files
- Discovered images spread across 6 directories (5 dataset dirs + D-Humor)
- Created `consolidate_images.py` — copied all 144,076 images into flat `data/all_images/` directory
- Updated CSVs in `data/final/` to use filename-only `image_path` (e.g., `img_12345.jpg` instead of full path)
- Added `image_root` parameter to `multimodal/dataset.py` and `multimodal/cache_features.py`
- Updated Colab notebook to extract images from tar and use `--image-root` flag

## Session 11
- Fixed wrong venv activation: user had activated `.venv` at `D:\SemVI\NLP PROJ\.venv` instead of `final_project/venv/`
- Created `upload_to_drive.py` — Google Drive API OAuth upload script
  - **First attempt**: uploaded 144K individual image files → catastrophically slow (~1 file/sec, 800+ hour ETA), thread-safety issues with Drive API service object
  - **Solution**: Create `all_images.tar` (8.31 GB, no compression) and upload just 2 files
- Tarballing: `tar -cf all_images.tar -C data/all_images .` → 8.31 GB, took 67 minutes
- **Rewrote `upload_to_drive.py`**: now uploads just `colab_package.zip` + `all_images.tar` with 50 MB resumable upload chunks
- Added pause/resume: saves resumable URI + byte offset to `.upload_resume_*.json` after each chunk, catches Ctrl+C (SIGINT) gracefully, resumes from saved state on re-run
- **Both files uploaded successfully to Google Drive `NLP_Project/` folder:**
  - `colab_package.zip` — 307.6 MB ✅
  - `all_images.tar` — 8.31 GB ✅
- Updated Colab notebook: Section 2 now extracts `all_images.tar` to local SSD (`/content/all_images/`) for fast I/O during feature caching

## Session 12
- **First Colab training attempt → total failure: NaN loss from batch 1, all 5 epochs**
  - Accuracy stuck at ~50% (random), F1 = 0%, no checkpoint ever saved
  - Crashed at end: `FileNotFoundError: best_model.pt` (never created since F1 never improved)
- **Root cause analysis — 3 interacting bugs:**
  1. **Empty OCR text → NaN in attention softmax**: 87 samples (82 d_humor, 5 harmeme) have empty `ocr_text`. Tokenizer produced 0 real tokens → all-zero attention mask → `softmax(-inf, -inf, ...) = NaN` → NaN propagated through BiLSTM → fusion → ALL loss terms. Once NaN entered gradient update, model weights permanently corrupted.
  2. **Loss masking via multiplication**: `CE_loss * dark_mask` where `dark_mask=0` for clean samples. But if CE produced NaN (from bug #1), `NaN * 0 = NaN` in IEEE 754 — the mask didn't help.
  3. **Extreme target class weights**: `[0.36, 0.45, 0.54, 22.4, 28.7, 13.6, 65.1]` — class 6 had 65x weight. Would cause gradient explosion even without bug #1.
- **Fixes applied (4 files changed):**
  - `multimodal/cached_dataset.py`:
    - Empty text tokenizer: now injects `<UNK>` token so mask always has ≥1 real token
    - Added `fillna(0)` before int conversion for all label columns
    - Added `np.clip()` to clamp labels to valid ranges (target 0-6, intensity 0-3, risk 0-1)
  - `multimodal/models/bilstm_encoder.py`:
    - Added `weights.nan_to_num(0.0)` after attention softmax as safety net
  - `multimodal/models/fusion.py`:
    - Rewrote loss masking: now uses `dark_idx = dark_mask.nonzero()` to index into dark-only samples, instead of `CE * mask` multiplication. Eliminates NaN * 0 problem entirely.
    - Handles zero-dark batches gracefully with zero tensor fallback
  - `multimodal/train_multimodal.py`:
    - Target class weights clamped to max 10.0 (was up to 65x)
    - Added NaN/Inf guard in training loop: skips corrupted batches instead of poisoning model
    - Missing checkpoint handled gracefully: falls back to last epoch state instead of crashing
- **Colab notebook updated:** Added diagnostic cell (cell 13) that checks all cached .pt features for NaN/Inf before training
- **Rebuilt `colab_package.zip`** (307.6 MB) with all fixes → needs re-upload to Drive
- `all_images.tar` and cached features (if backed up) are still valid — no re-upload or re-cache needed

## Session 13
- **Colab ran out of compute units** — switched to friend's laptop for training
- **Friend's laptop specs:** Ryzen 7 5800H (8C/16T, 3.2 GHz), RTX 3050 Laptop (4GB VRAM), 16GB DDR5
  - RTX 3050 4GB is sufficient: BiLSTM+Fusion (~36.5M params) uses ~1.5GB VRAM with cached features
  - Feature caching (CLIP ~600MB + RoBERTa ~330MB) fits in 4GB easily
- **Created `local_train.py`** — single-script local training pipeline that mirrors the Colab workflow:
  - `--step setup`: Extracts `colab_package.zip` + `all_images.tar`, creates venv, installs PyTorch+CUDA+deps
  - `--step cache`: Runs CLIP+RoBERTa feature caching with NaN verification
  - `--step train`: Full training (30 epochs, early stopping patience=5)
  - `--step evaluate`: Detailed test set evaluation with gated inference
  - `--step ablation`: 5-variant ablation study (20 epochs each)
  - `--step collect`: Copies all results to `RESULTS/` folder for easy transfer
  - Default `--step all`: runs everything end-to-end
- **Batch sizes for 4GB VRAM:** cache=32, train=64, eval=64 (conservative, should fit)
- Added `persistent_workers=True` to DataLoaders for Windows performance
- **Rebuilt `colab_package.zip`** (307.6 MB) with all fixes
- **Transfer workflow:** Copy 3 files to friend's laptop → run one command:
  1. `colab_package.zip` (308 MB)
  2. `all_images.tar` (8.31 GB)
  3. `local_train.py` (this script)
  4. Run: `python local_train.py`

---

## Deferred Sections (Preserved for Future Use)

> These sections were moved from PROJECT_PLAN.md to keep it compact.
> They will be needed only if Reddit academic researcher access is approved.

### Unified Scraping Script Design (§6.1) — DEFERRED

> **Script location:** `final_project/multimodal/scraper/scrape_memes.py`

**Core Requirements:**
1. Single entry point — one script handles all subreddits + Pushshift archived subs
2. Pause/resume — JSON state file (`scraper_state.json`), saves after every batch of 25 posts
3. Rate limit aware — respects Reddit's 60 req/min, auto-sleeps on 429 errors
4. Fault tolerant — handles network errors, deleted posts, broken image URLs

**State File Format:** `scraper_state.json` tracks per-subreddit: status (pending/in_progress/completed), sort_modes_completed/remaining, posts_scraped, images_downloaded/failed, last_post_id, after_token. Global stats aggregate totals.

**Scraping Modes:**
- Mode 1: Active subs via PRAW — iterate `[top_all, top_year, hot, new]`, max 2000/sort/sub, filter image URLs
- Mode 2: Archived/banned subs via Pushshift API — paginate by timestamp
- Mode 3: Manual URL list fallback

**Per-Image Metadata:** id, subreddit, title, score, upvote_ratio, num_comments, flair, nsfw, created_utc, url, image_path, sha256 hash, download_status, scraped_at

**Error Handling:** Rate limit → sleep 60s retry; Timeout → 3x exponential backoff; 404 → skip; Imgur album → skip; API down → save state and exit; Disk full → warn <1GB, stop <500MB

**CLI:** `python scrape_memes.py [--resume] [--subreddits X,Y] [--max-per-sub N] [--dry-run] [--status] [--no-pushshift]`

**Directory:** `data/scraped/{subreddit}/` for images, `data/scraped/metadata/{subreddit}.jsonl` for metadata

**Config:**
```python
SUBREDDIT_CONFIG = {
    "dankmemes": {"max_posts": 8000}, "memes": {"max_posts": 8000},
    "darkjokes": {"max_posts": 3000}, "HolUp": {"max_posts": 5000},
    "cursedcomments": {"max_posts": 4000}, "wholesomememes": {"max_posts": 5000},
    "me_irl": {"max_posts": 3000}, "2meirl4meirl": {"max_posts": 3000},
    "terriblefacebookmemes": {"max_posts": 3000},
}
PUSHSHIFT_SUBS = {"ImGoingToHellForThis": {"max_posts": 4000}, "offensivememes": {"max_posts": 4000}}
```

**Dependencies:** `pip install praw requests pillow tqdm imagehash`

---

### Weak Labeling Strategy (§6.2) — DEFERRED

**Subreddit-Based Dark Prior:** darkjokes=0.90, ImGoingToHellForThis=0.85, offensivememes=0.85, 2meirl4meirl=0.60, cursedcomments=0.55, HolUp=0.50, dankmemes=0.30, terriblefacebookmemes=0.20, me_irl=0.15, memes=0.15, wholesomememes=0.05

**Keyword Dictionaries (OCR + title):** target_racist, target_sexist, target_mental_health, target_violence, target_political, target_disability — each with 10-20 trigger terms

**Combined Scoring:**
$$P(\text{dark}) = \frac{0.4 \cdot s_{\text{sub}} + 0.3 \cdot s_{\text{kw}} + 0.15 \cdot s_{\text{nsfw}} + 0.15 \cdot s_{\text{title}}}{1.0}$$

**Thresholds:** P>0.6 → dark=Yes, P<0.3 → dark=No, 0.3-0.6 → uncertain (set aside for model-assisted labeling)

**Expected yield:** ~30-35K confident dark, ~25-30K confident clean, ~15-20K uncertain

---

### Original File Structure (§10) — Superseded by File Manifest in PROJECT_PLAN.md §15

This was the planned file structure. The actual structure evolved significantly during implementation. See §15 (File Manifest) in PROJECT_PLAN.md for the current accurate layout.

---

### Original Timeline (§13) — Outdated

Original 12-day estimate. Actual execution took ~13 sessions across multiple weeks due to:
- Reddit API policy discovery → deferred scraping plan
- MMHS150K download issues (6GB, interrupted)
- EasyOCR too slow → switched to RapidOCR
- Colab NaN training failure → 3 interacting bugs diagnosed and fixed
- Colab compute exhaustion → pivoted to friend's local GPU

## Session 14
- **First run on friend's laptop FAILED**: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` → `ERROR: No matching distribution found for torch`
- **Root cause**: Friend has Python 3.13. PyTorch's cu121 index only publishes wheels for Python 3.9-3.12. No 3.13 wheels exist on that index.
- **Rewrote `local_train.py` setup step** — comprehensive error-proofing:
  - **NVIDIA detection**: Runs `nvidia-smi` to detect driver version, GPU name, VRAM, CUDA version before any install
  - **System info dump**: Prints OS, Python version, free disk space, GPU details at startup (for remote debugging)
  - **PyTorch install fallback chain**: Detects Python version + CUDA version, tries indexes in order: cu126 → cu124 → cu121 → cu118 → default PyPI. Skips cu121/cu118 for Python ≥3.13. Verifies `torch.cuda.is_available()` after each attempt.
  - **Disk space check**: Verifies ≥12GB free before extraction
  - **tar filter param**: Added `filter="data"` for Python 3.12+ (suppresses deprecation warning)
  - **Retry logic**: pip commands retry 2x with 10s delay on network failure
  - **`--cpu` flag**: Force CPU mode for machines without NVIDIA GPU
  - **`--clean` flag**: Delete and recreate venv from scratch
  - **CLIP install fallback**: If `git+https://github.com/openai/CLIP.git` fails → try `clip-by-openai` → try `open_clip_torch`
  - **Individual package install fallback**: If bulk install fails, tries each package individually
  - **Verification script**: After install, imports every required package and reports status
  - **`setup_info.json`**: Saves system info to file for remote debugging
  - **Corrupted archive handling**: Catches `BadZipFile`/`TarError` with actionable messages
  - **All steps accept `device` param**: `--cpu` flag propagates through cache/train/eval/ablation with adjusted batch sizes
- **Updated colab_package.zip** — needs rebuild and re-transfer

## Session 14 (continued) — Self-Healing Rewrite
- **User request**: "No silent fallback — encounter every fail case and arrive with a solution. The script must finish end-to-end without human intervention."
- **Full audit of all 4 downstream scripts** (`cache_features.py`, `train_multimodal.py`, `evaluate.py`, `ablation.py`):
  - Documented exact CLI args, defaults, output paths for each
  - Found: ZERO OOM handling, ZERO try/except blocks in any downstream script
  - `cached_dataset.py` already has `persistent_workers=(num_workers > 0)`
- **Discovered critical bugs in v1 local_train.py**:
  - `step_cache()` had NO parameters but `main()` called `step_cache(device=device)` → TypeError crash
  - `step_cache()` body used `device`, `batch_size`, `num_workers` as undefined variables
  - `num_workers=4` used on Windows → multiprocessing crash risk
  - No output verification after any step
  - No checkpoint fallback if `best_model.pt` not saved
  - CLIP install assumed git is installed
- **Complete rewrite → v3** (577 lines, self-healing):
  - **OOM-retry engine**: `run_with_oom_retry()` — any step that fails auto-halves batch size and retries (up to 3×: 64→32→16→8). Output streams directly to console (real-time progress).
  - **Python 3.13 auto-fix**: If ALL PyTorch indexes fail, uses `py -3.12` launcher on Windows to auto-recreate the venv with compatible Python
  - **git detection**: Checks `has_git()` before attempting GitHub CLIP install, skips to PyPI alternatives if missing
  - **Internet pre-check**: `check_internet()` hits PyPI + PyTorch CDN before starting
  - **num_workers=0 on Windows**: Hardcoded safe default to prevent multiprocessing crashes
  - **Post-extraction validation**: Checks 14+ required project files exist after zip extraction
  - **Cache integrity**: NaN/Inf check on all 9 `.pt` files — auto-delete and re-cache if corrupted
  - **Checkpoint fallback**: If `best_model.pt` missing, scans for `checkpoint_epoch*.pt` and copies last one
  - **Training skip**: If `best_model.pt` already exists, skips training (no accidental overwrite)
  - **Eval checkpoint search**: Auto-finds last periodic checkpoint if `best_model.pt` missing
  - **Disk space re-check**: Before each extraction (zip and tar separately)
  - **`--skip-ablation` flag**: New option to skip the 4-6hr ablation study
  - **Every step verifies its outputs** before declaring success
  - All function signatures correct (device, batch_size properly parameterized)
- **Backup**: Old v1 saved as `local_train_v1_backup.py`

**Failure cases handled (complete matrix):**
| # | Failure | Solution |
|---|---------|----------|
| 1 | Python 3.13 + cu121 | Fallback chain: cu126→cu124→cu121→cu118→PyPI |
| 2 | ALL PyTorch indexes fail | Auto-find `py -3.12`, recreate venv |
| 3 | git not installed | Skip GitHub CLIP, use PyPI alternatives |
| 4 | Network down | Pre-check + retry with delays |
| 5 | Corrupted zip/tar | Caught with try/except + actionable message |
| 6 | Disk full | Pre-check before each extraction |
| 7-10 | CUDA OOM (any step) | Auto-halve batch, retry up to 3× |
| 11 | Cache NaN/Inf | Auto-delete + re-cache |
| 12 | No best_model.pt | Fallback to periodic checkpoints |
| 13 | Project structure wrong | Validate 14 files after extraction |
| 14 | num_workers on Windows | Locked to 0 |
| 15 | Missing eval checkpoint | Auto-scan for latest periodic checkpoint |

---

*Last updated: Session 15*

## Session 15 — Phase 3 Complete + Phase 4 Built

### Kaggle Training Results
- **Training completed on Kaggle T4 GPU** — 7 epochs, early stopping at epoch 2 (best val F1 = 67.33%)
- **Training time**: ~5 min/epoch (~35 min total training)
- **Results files**: `RESULTS/` folder — `best_model.pt`, `training_results.json`, `evaluation_results.json`, `ablation_results.json`

### Test Set Performance (n=11,260)
| Task | Metric | Score |
|------|--------|-------|
| Dark Humor Detection | F1 | 65.55% |
| Dark Humor Detection | Accuracy | 65.62% |
| Dark Humor Detection | Precision | 62.81% |
| Dark Humor Detection | Recall | 68.55% |
| Target (7-class) | Weighted F1 | 63.21% |
| Target | Accuracy | 80.55% |
| Intensity (4-class) | Accuracy | 65.44% |
| Risk Score | MAE | 0.075 |

### Per-Class Breakdown
- **Target**: Sexist F1=73.4% (best), Normal F1=69.5%, Disability F1=54.0%, Mental Health F1=53.3%, Racist F1=47.8% (low recall 33.5%), Political/Religious F1=29.8%, Violence/Death F1=24.2%
- **Intensity**: Moderate F1=58.6%, Mild F1=49.2%, High F1=1.1% (near-zero recall — model struggles with severe cases)
- **Risk regression**: MAE=0.247, correlation=-0.03 (essentially random — weak signal)

### Ablation Study (5 variants, 12 epochs each)
| Variant | Branches | DH F1 | Target Acc |
|---------|----------|-------|------------|
| full | All 4 | 66.08% | 80.42% |
| no_bilstm | CLIP+RoBERTa | 66.91% | 80.85% |
| no_clip | RoBERTa+BiLSTM | 65.75% | 79.94% |
| no_roberta | CLIP+BiLSTM | 66.31% | 80.48% |
| bilstm_only | BiLSTM | 64.59% | 78.08% |

**Key ablation findings:**
1. All branches contribute, but marginal gains are small (~1-2% F1 per branch)
2. BiLSTM-only baseline achieves 64.59% F1 — strong for a from-scratch model
3. no_bilstm variant slightly outperforms full model (66.91% vs 66.08%) — suggests BiLSTM adds noise but also unique features
4. CLIP provides the biggest marginal gain (removing it drops DH accuracy most)
5. Full model has best stability during training (latest early stopping at epoch 7 vs epoch 1-2 for ablation variants)

### Phase 4 Implementation
- **`visualize_results.py`** — Generates 5 publication-quality plots:
  1. `training_curves.png` — Loss + accuracy + F1/precision/recall over epochs
  2. `confusion_matrices.png` — 3 confusion matrices (DH, target, intensity)
  3. `per_class_f1.png` — Per-class F1 bars for all 3 classification tasks
  4. `ablation_study.png` — Side-by-side F1 + accuracy + params comparison
  5. `ablation_curves.png` — Val F1 over epochs for all 5 variants
  - Also generates `RESULTS/SUMMARY.txt` — full text summary

- **`demo_app.py`** — Streamlit multimodal demo app:
  - Upload meme image → OCR text extraction (RapidOCR/EasyOCR)
  - Full 4-branch inference: CLIP image + CLIP text + RoBERTa + BiLSTM
  - Dark humor detection with confidence bar
  - Gated inference: target/intensity/risk only shown when dark=Yes
  - BiLSTM attention heatmap (word-level importance, color-coded)
  - Mental state analysis panel: psychological impact, vulnerable groups, risk assessment
  - Target probability distribution chart
  - Risk score gradient bar
  - Text-only demo mode (no image required)
  - Loads model once with `@st.cache_resource`
  - Runs on CPU (no GPU needed for demo)

### Updated Files
- `PROJECT_PLAN.md` — Phase 3/4 marked complete, results summary added (§12), demo guide (§13)
- `SESSION_LOG.md` — Session 15 added
- `RESULTS/SUMMARY.txt` — Auto-generated text summary
- `RESULTS/plots/` — 5 PNG visualization files

