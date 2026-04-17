# Prompted Segmentation for Drywall QA

Fine-tuned CLIPSeg for text-conditioned binary segmentation of cracks and taping areas in drywall images.

---

## Quick Start

Five commands to reproduce results from scratch:

```bash
# 1. Set up the conda environment
bash setup_env.sh
conda activate drywall

# 2. Download raw datasets from Roboflow
python data/download_data.py

# 3. Convert annotations to binary masks and split into train/val/test
python data/prepare_data.py

# 4. Train with seed 42 (swap --seed for 1337 or 2025 for other runs)
python src/train.py --config configs/config.yaml --seed 42

# 5. Evaluate the best checkpoint
python src/eval.py --checkpoint runs/checkpoints/best/model.pt
```

---

## Environment Setup

**Requirements:** Windows 11 / Linux / macOS, conda, CUDA-capable GPU (4 GB+ VRAM).

```bash
# Create and activate the environment
conda create -n drywall python=3.11 -y
conda activate drywall

# PyTorch with CUDA 12.6
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# All other dependencies
pip install -r requirements.txt
```

> **Google Colab:** Upload the repo, then run `pip install -r requirements.txt` in a cell.  
> Change `batch_size_local` → `batch_size_colab` in `configs/config.yaml` before training.

---

## Data Download

Datasets are hosted on Roboflow. The download script handles authentication and format conversion automatically.

```bash
python data/download_data.py
```

This saves raw data to `data/raw/`:
- `data/raw/taping/` — drywall-join-detect dataset (taping areas)
- `data/raw/cracks/` — cracks-3ii36 dataset (crack segmentation)

---

## Training

### Local (RTX 3050 Ti / 4 GB VRAM)

```bash
python src/train.py --config configs/config.yaml --seed 42
```

Key settings used: `batch_size_local=2`, `gradient_accumulation_steps=8` → effective batch = 16.

### Google Colab (T4 / 16 GB VRAM)

1. Mount Google Drive or clone this repo.
2. In `configs/config.yaml`, change `batch_size_local` to `batch_size_colab` (or pass `--batch_size 16`).
3. Run the same command above.

Checkpoints are saved to `runs/checkpoints/`. The best checkpoint (by val IoU) is written to `runs/checkpoints/best/model.pt`.

---

## Evaluation

```bash
# Evaluate with the canonical prompts (default)
python src/eval.py --checkpoint runs/checkpoints/best/model.pt

# Evaluate with a custom prompt
python src/eval.py --checkpoint runs/checkpoints/best/model.pt --prompt "hairline crack"

# Evaluate all prompts in the prompt bank (consistency test)
python src/eval.py --checkpoint runs/checkpoints/best/model.pt --all-prompts
```

Output masks are saved as single-channel PNG files (values 0 or 255) in `predictions/`.

---

## Project Structure

```
drywall-prompted-seg/
│
├── README.md               ← This file
├── requirements.txt        ← Python dependencies
├── setup_env.sh            ← One-shot environment setup script
├── seeds.txt               ← Reproducibility seeds: 42, 1337, 2025
│
├── configs/
│   └── config.yaml         ← All hyperparameters and paths (single source of truth)
│
├── data/                   ← Raw + processed datasets (not committed to git)
│   ├── download_data.py    ← [Phase 2] Downloads from Roboflow
│   └── prepare_data.py     ← [Phase 2] Converts annotations → binary masks
│
├── src/
│   ├── __init__.py
│   ├── prompt_bank.py      ← Text prompt phrasings per concept
│   ├── dataset.py          ← [Phase 3] PyTorch Dataset class
│   ├── model.py            ← [Phase 3] CLIPSeg wrapper + loss
│   ├── train.py            ← [Phase 4] Training loop
│   └── eval.py             ← [Phase 5] Evaluation + threshold search
│
├── baselines/              ← [Phase 6] Zero-shot CLIPSeg, Grounded-SAM-2
├── notebooks/              ← [Phase 6] EDA and result visualisation
│
├── runs/                   ← Training outputs (checkpoints, logs)
├── predictions/            ← Inference output masks
│
└── report/
    ├── report_template.md  ← Pre-structured report template
    └── figures/            ← Saved plots and triptych images
```

---

## Results

*To be filled in after training.*

| Concept | Prompt | IoU | Dice | Threshold |
|---------|--------|-----|------|-----------|
| crack   | segment crack | — | — | — |
| taping  | segment taping area | — | — | — |

---

## Seeds & Reproducibility

Three independent runs are used to report mean ± std metrics:

| Run | Seed |
|-----|------|
| 1   | 42   |
| 2   | 1337 |
| 3   | 2025 |

Seeds are applied to Python `random`, `numpy`, and `torch` at the start of every script. See `seeds.txt`.
