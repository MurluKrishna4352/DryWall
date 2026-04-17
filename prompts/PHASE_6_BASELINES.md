# PHASE 6: Baselines & Colab Notebook
# Paste this into Claude Code after Phase 5 is complete and working

## Context Reminder

The core pipeline is done: data → dataset → training → evaluation → predictions → visualizations. Now we build the comparison baselines (to show in the report) and the Colab notebook (for full training).

## What To Build In This Phase

### File 1: `baselines/clipseg_zeroshot.py`

**Command line:**
```bash
python baselines/clipseg_zeroshot.py --config configs/config.yaml --split test
```

**What it does:**
- Load pretrained CLIPSeg (`CIDAS/clipseg-rd64-refined`) — NO fine-tuning, NO checkpoint loading
- Run on test set with canonical prompts
- Use default threshold 0.5
- Compute IoU and Dice per concept
- Print results table
- Save to `runs/zeroshot_results.json`

**Purpose:** This gives the "before fine-tuning" numbers for the report. The improvement from zero-shot to fine-tuned shows the value of domain adaptation.

This is simple — just the inference + eval parts of the pipeline without any training. Reuse the PromptedSegDataset and eval utilities from `src/`.

### File 2: `baselines/grounded_sam2.py`

**NOTE AT THE TOP OF FILE:** `# This script runs on Google Colab ONLY — requires ~8GB VRAM`

**Command line (on Colab):**
```bash
python baselines/grounded_sam2.py --data_root data/processed --split test
```

**What it does:**
- Install dependencies (in comments, for Colab):
  ```bash
  pip install groundingdino-py segment-anything-2
  # Or use the IDEA-Research repos directly
  ```
- Load Grounding DINO (SwinT variant — smallest) and SAM 2 (hiera_small — smallest)
- For each test image, for each concept's canonical prompt:
  1. Run Grounding DINO with the text prompt → get bounding boxes
  2. Feed bounding boxes to SAM 2 → get masks
  3. Union all instance masks into one binary mask
  4. Compute IoU and Dice vs ground truth
- Print results table
- Save to `runs/grounded_sam2_results.json`

**Handle the case where Grounding DINO finds no objects** (returns empty boxes) → produce all-black mask.

**Handle imports gracefully:** Since this only runs on Colab, wrap the imports in try/except and print a clear message if packages aren't installed:
```python
try:
    from groundingdino.util.inference import load_model, predict
    from segment_anything import sam_model_registry, SamPredictor
except ImportError:
    print("This baseline requires groundingdino and segment-anything packages.")
    print("Run on Google Colab with: pip install groundingdino-py segment-anything-2")
    sys.exit(1)
```

### File 3: `notebooks/01_data_exploration.ipynb`

A Jupyter notebook for visual sanity checking. Convert this to notebook format (JSON cells).

**Cells:**

1. **Markdown:** "# Data Exploration — Drywall Segmentation Datasets"

2. **Code:** Imports and setup

3. **Code:** Load 10 random images + masks from each concept/split, display in a grid

4. **Code:** Dataset statistics:
   - Count images per concept per split
   - Image size distribution (are they all the same size?)
   - Mask coverage distribution (histogram): what percentage of pixels are foreground?
   - Identify any all-black masks (no annotations) or all-white masks (probably errors)

5. **Code:** Overlay visualization — show 5 images with masks overlaid in green

6. **Code:** Check for label noise — find the 5 smallest masks (by pixel count) per concept and display them. Are they real or annotation errors?

7. **Markdown:** Notes section for the user to write observations

### File 4: `notebooks/02_train_colab.ipynb`

The Colab notebook for full training. This is a self-contained notebook that someone can open in Colab and run top-to-bottom.

**Cells:**

1. **Markdown:** 
   ```
   # Prompted Segmentation for Drywall QA — Colab Training
   
   This notebook runs the full training pipeline on a Colab GPU.
   
   **Steps:**
   1. Install dependencies
   2. Upload/mount data
   3. Run training (3 seeds)
   4. Evaluate
   5. Generate predictions
   6. Save everything to Google Drive
   ```

2. **Code:** GPU check
   ```python
   !nvidia-smi
   import torch
   print(f"CUDA available: {torch.cuda.is_available()}")
   print(f"GPU: {torch.cuda.get_device_name(0)}")
   ```

3. **Code:** Install dependencies
   ```python
   !pip install transformers albumentations opencv-python-headless pycocotools roboflow tqdm pyyaml scikit-learn
   ```

4. **Code:** Mount Google Drive
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

5. **Code:** Clone/copy project files
   ```python
   # Option A: Clone from GitHub
   # !git clone https://github.com/YOUR_USERNAME/drywall-prompted-seg.git
   # %cd drywall-prompted-seg
   
   # Option B: Copy from Google Drive
   # !cp -r /content/drive/MyDrive/drywall-prompted-seg /content/drywall-prompted-seg
   # %cd /content/drywall-prompted-seg
   ```

6. **Code:** Download and prepare data (if not already done)
   ```python
   !python data/download_data.py --api_key YOUR_KEY
   !python data/prepare_data.py --visualize
   ```

7. **Code:** Training — Seed 42
   ```python
   !python src/train.py --config configs/config.yaml --seed 42 --batch_size 16 --run_name seed_42
   ```

8. **Code:** Training — Seed 1337
   ```python
   !python src/train.py --config configs/config.yaml --seed 1337 --batch_size 16 --run_name seed_1337
   ```

9. **Code:** Training — Seed 2025
   ```python
   !python src/train.py --config configs/config.yaml --seed 2025 --batch_size 16 --run_name seed_2025
   ```

10. **Code:** Threshold tuning (on best seed — pick the one with highest val dice)
    ```python
    !python src/threshold_tune.py --checkpoint runs/checkpoints/seed_42/model.pt --config configs/config.yaml
    ```

11. **Code:** Evaluation
    ```python
    !python src/eval.py --checkpoint runs/checkpoints/seed_42/model.pt --config configs/config.yaml --split test --threshold_crack 0.35 --threshold_taping 0.50
    ```

12. **Code:** Generate predictions
    ```python
    !python src/predict.py --checkpoint runs/checkpoints/seed_42/model.pt --config configs/config.yaml --split test --threshold_crack 0.35 --threshold_taping 0.50
    ```

13. **Code:** Generate visualizations
    ```python
    !python src/viz.py --checkpoint runs/checkpoints/seed_42/model.pt --config configs/config.yaml
    ```

14. **Code:** Run zero-shot baseline
    ```python
    !python baselines/clipseg_zeroshot.py --config configs/config.yaml --split test
    ```

15. **Code:** Run Grounded-SAM-2 baseline
    ```python
    !pip install groundingdino-py segment-anything-2
    !python baselines/grounded_sam2.py --data_root data/processed --split test
    ```

16. **Code:** Save everything to Google Drive
    ```python
    import shutil
    save_dir = "/content/drive/MyDrive/drywall-results"
    shutil.copytree("runs", f"{save_dir}/runs", dirs_exist_ok=True)
    shutil.copytree("predictions", f"{save_dir}/predictions", dirs_exist_ok=True)
    shutil.copytree("report/figures", f"{save_dir}/figures", dirs_exist_ok=True)
    print(f"Saved to {save_dir}")
    ```

17. **Markdown:** "## Done! Download results from Google Drive and fill in the report."

**Each code cell should have a markdown cell above it explaining what it does and why.**

## Code Style

- All baselines reuse utilities from `src/` (dataset loading, metric computation)
- Graceful error handling for missing packages
- Clear comments and docstrings
- Notebook cells should be self-explanatory with markdown headers
