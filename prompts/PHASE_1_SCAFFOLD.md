# PHASE 1: Project Scaffold & Configuration
# Paste this entire prompt into Claude Code

## Context (Read This First — Don't Act On It Yet)

I'm building a **text-conditioned segmentation pipeline** for a take-home assignment from a construction robotics company (Origin). The goal: given an image of a drywall wall and a text prompt like "segment crack" or "segment taping area", the model produces a binary mask (PNG, single-channel, values {0, 255}) highlighting the relevant region.

I'm fine-tuning **CLIPSeg** (`CIDAS/clipseg-rd64-refined` from HuggingFace) on two Roboflow datasets:
- Dataset 1 (Taping areas): https://universe.roboflow.com/objectdetect-pu6rn/drywall-join-detect
- Dataset 2 (Cracks): https://universe.roboflow.com/fyp-ny1jt/cracks-3ii36

**My setup:** Windows 11, RTX 3050 Ti (4GB VRAM), Python 3.11 via conda. Final training will happen on Google Colab T4 (16GB). I'm new to deep learning — code must be clean, well-commented, and beginner-friendly.

## What To Build In This Phase

Create the project folder structure and these foundation files ONLY. Do not build training code, dataset classes, or evaluation code yet — those come in later phases.

### Folder Structure

```
drywall-prompted-seg/
│
├── README.md
├── requirements.txt
├── setup_env.sh
├── seeds.txt
│
├── configs/
│   └── config.yaml
│
├── data/
│   (empty — scripts come in Phase 2)
│
├── src/
│   ├── __init__.py
│   └── prompt_bank.py
│
├── baselines/
│   (empty — comes in Phase 6)
│
├── notebooks/
│   (empty — comes in Phase 6)
│
├── runs/
│   └── .gitkeep
│
├── predictions/
│   └── .gitkeep
│
└── report/
    ├── report_template.md
    └── figures/
        └── .gitkeep
```

### File 1: `configs/config.yaml`

ALL hyperparameters live here. No magic numbers anywhere in code. Every script loads this file.

```yaml
# Model
model:
  name: "CIDAS/clipseg-rd64-refined"
  image_size: 352  # CLIPSeg's native resolution

# Training
training:
  epochs: 40
  batch_size_local: 2        # For 3050 Ti (4GB)
  batch_size_colab: 16       # For Colab T4 (16GB)
  gradient_accumulation_steps: 8  # Effective batch = batch_size × this
  learning_rate_decoder: 1.0e-4
  learning_rate_encoder: 1.0e-5
  weight_decay: 0.01
  warmup_fraction: 0.05      # 5% of total steps
  early_stopping_patience: 7
  mixed_precision: true

# Loss
loss:
  bce_weight: 0.5
  dice_weight: 0.5

# Data
data:
  train_dir: "data/processed"
  num_workers: 2
  pin_memory: true

# Augmentation
augmentation:
  horizontal_flip_prob: 0.5
  rotation_limit: 10
  brightness_limit: 0.2
  contrast_limit: 0.2

# Evaluation
evaluation:
  default_threshold: 0.5
  threshold_search_range: [0.1, 0.9]
  threshold_search_steps: 17

# Seeds for reproducibility
seeds: [42, 1337, 2025]

# Paths
paths:
  checkpoint_dir: "runs/checkpoints"
  predictions_dir: "predictions"
  figures_dir: "report/figures"
```

### File 2: `src/prompt_bank.py`

```python
"""
Prompt bank for text-conditioned segmentation.

Each concept has multiple phrasings. During training, we randomly sample one
per image to prevent the model from memorizing a single exact string.
During evaluation, we test ALL phrasings to measure consistency.
"""

PROMPT_BANK = {
    "crack": [
        "segment crack",
        "segment wall crack",
        "segment the crack",
        "crack",
        "wall crack",
        "cracks on surface",
        "fracture in drywall",
        "hairline crack",
    ],
    "taping": [
        "segment taping area",
        "segment joint",
        "segment tape",
        "segment drywall seam",
        "drywall joint",
        "taping area",
        "seam between drywall sheets",
        "joint compound area",
    ],
}

# The default prompt for each concept — used during evaluation unless overridden
CANONICAL_PROMPTS = {
    "crack": "segment crack",
    "taping": "segment taping area",
}
```

### File 3: `requirements.txt`

```
torch>=2.4.0
torchvision>=0.19.0
transformers>=4.40.0
Pillow>=10.0.0
numpy>=1.24.0
opencv-python>=4.8.0
albumentations>=1.3.0
matplotlib>=3.7.0
pyyaml>=6.0
tqdm>=4.65.0
roboflow>=1.1.0
pycocotools>=2.0.0
scikit-learn>=1.3.0
```

### File 4: `setup_env.sh`

A bash script (also works as reference for manual setup on Windows):
```bash
# Create conda environment
conda create -n drywall python=3.11 -y
conda activate drywall

# Install PyTorch with CUDA 12.6
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install other dependencies
pip install -r requirements.txt

# Verify GPU
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

### File 5: `seeds.txt`

```
42, 1337, 2025
```

### File 6: `src/__init__.py`

Empty file (just makes `src` a Python package).

### File 7: `README.md`

A clear README with:
- Project title: "Prompted Segmentation for Drywall QA"
- One-line description: "Fine-tuned CLIPSeg for text-conditioned binary segmentation of cracks and taping areas in drywall images."
- Sections: Quick Start (5 commands to reproduce), Environment Setup, Data Download, Training (local + Colab instructions), Evaluation, Project Structure, Results (placeholder table), Seeds & Reproducibility
- The Quick Start should show:
  1. `conda env create` / setup
  2. `python data/download_data.py`
  3. `python data/prepare_data.py`
  4. `python src/train.py --config configs/config.yaml --seed 42`
  5. `python src/eval.py --checkpoint runs/checkpoints/best/model.pt`

### File 8: `report/report_template.md`

A markdown report template with these sections pre-structured (content as placeholders to fill in later):

1. **Goal Summary** — 1 paragraph placeholder
2. **Approach** — why CLIPSeg, how fine-tuned, prompt bank strategy
3. **Data** — table placeholder: concept, split, count
4. **Training Details** — hyperparameters table, augmentation choices
5. **Results: Correctness** — IoU/Dice table placeholder per concept per prompt
6. **Results: Consistency** — paraphrase stability, cross-concept specificity placeholders
7. **Visual Examples** — placeholders for 8 triptych images (4 per concept: 2 good, 2 bad)
8. **Baseline Comparisons** — table: CLIPSeg zero-shot vs fine-tuned vs Grounded-SAM-2 vs SAM 3
9. **Failure Analysis** — bullet placeholders
10. **Runtime & Footprint** — table: model size, train time, inference time, GPU used
11. **Reproducibility** — seeds, hardware, software versions

## Code Style Rules

- Every file starts with a module docstring (2-3 sentences)
- Use `pathlib.Path` for all paths
- Use type hints on function signatures
- Group imports: stdlib → third-party → local
- No hardcoded values — everything from config.yaml or argparse
