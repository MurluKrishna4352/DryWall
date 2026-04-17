# PHASE 5: Evaluation, Prediction & Visualization
# Paste this into Claude Code after Phase 4 training script works on a --subset 50 run

## Context Reminder

We now have a trained model (or at least a mini-trained one from `--subset 50`). We need:
- Evaluation script with correctness AND consistency metrics
- Prediction script that outputs PNGs in the exact submission format
- Threshold tuning script to find optimal threshold per concept
- Visualization script for the report's triptych images

## What To Build In This Phase

### File 1: `src/threshold_tune.py`

**Run FIRST** — the thresholds it finds are used by eval.py and predict.py.

**Command line:**
```bash
python src/threshold_tune.py --checkpoint runs/checkpoints/best/model.pt --config configs/config.yaml
```

**What it does:**
- Loads the trained model
- For EACH concept separately:
  - Runs inference on all VAL set images (not test — we never optimize on test)
  - For thresholds from 0.1 to 0.9 in 0.05 steps:
    - Binarize predictions at that threshold
    - Compute F1 score (harmonic mean of precision and recall)
  - Picks the threshold that maximizes F1
- Prints results:
  ```
  Threshold tuning results (on validation set):
  ┌─────────┬──────────────┬──────────┐
  │ Concept │ Best Thresh  │ Best F1  │
  ├─────────┼──────────────┼──────────┤
  │ crack   │ 0.35         │ 0.672    │
  │ taping  │ 0.50         │ 0.781    │
  └─────────┴──────────────┴──────────┘
  
  Use in predict.py:
    python src/predict.py --threshold_crack 0.35 --threshold_taping 0.50
  ```
- Saves to `runs/threshold_results.json`

**Why per-concept thresholds matter:**
Cracks are thin (few positive pixels) → the model tends to be under-confident → lower threshold captures more true cracks. Taping areas are larger → model is well-calibrated → 0.5 works fine.

### File 2: `src/eval.py`

**Command line:**
```bash
python src/eval.py --checkpoint runs/checkpoints/best/model.pt --config configs/config.yaml --split test --threshold_crack 0.35 --threshold_taping 0.50
```

**What it computes and prints:**

#### A. Correctness Metrics

For each test image:
1. Run inference with the CANONICAL prompt for that concept
2. Apply concept-specific threshold
3. Compute IoU and Dice vs ground truth

Aggregate and print:
```
CORRECTNESS METRICS (test set)
┌─────────┬────────────────────┬───────┬───────┬──────────┐
│ Concept │ Prompt             │ IoU   │ Dice  │ N images │
├─────────┼────────────────────┼───────┼───────┼──────────┤
│ crack   │ segment crack      │ 0.XXX │ 0.XXX │ XX       │
│ taping  │ segment taping area│ 0.XXX │ 0.XXX │ XX       │
├─────────┼────────────────────┼───────┼───────┼──────────┤
│ OVERALL │ (mean)             │ 0.XXX │ 0.XXX │ XX       │
└─────────┴────────────────────┴───────┴───────┴──────────┘
```

Also compute per-prompt breakdown — run EVERY prompt in the bank on test images:
```
PER-PROMPT BREAKDOWN
┌─────────┬─────────────────────────────┬───────┬───────┐
│ Concept │ Prompt                      │ IoU   │ Dice  │
├─────────┼─────────────────────────────┼───────┼───────┤
│ crack   │ segment crack               │ 0.XXX │ 0.XXX │
│ crack   │ segment wall crack          │ 0.XXX │ 0.XXX │
│ crack   │ wall crack                  │ 0.XXX │ 0.XXX │
│ crack   │ ... (all prompts)           │       │       │
│ taping  │ segment taping area         │ 0.XXX │ 0.XXX │
│ taping  │ ... (all prompts)           │       │       │
└─────────┴─────────────────────────────┴───────┴───────┘
```

#### B. Consistency Metrics

**Test 1 — Prompt Paraphrase Stability:**
For each test image:
- Generate masks with ALL prompts for its correct concept (e.g., all 8 crack prompts)
- Compute pairwise IoU between every pair of resulting masks
- Average across all pairs and all images

Report: `Mean Pairwise IoU = 0.XXX` (higher = model doesn't care about exact phrasing = good)

**Test 2 — Cross-Concept Specificity:**
For each test image:
- Run the WRONG concept's prompts (e.g., "segment crack" on a taping image)
- Measure what fraction of pixels the model falsely predicts as positive
- Average across all wrong-concept prompts and all images

Report: `Mean False Positive Rate = X.XX%` (lower = model actually understands the prompt = good)

**Test 3 — Scene Robustness (optional but impressive):**
- Compute mean brightness of each test image → bucket into dark/medium/bright (thirds)
- Compute mask coverage of each test image → bucket into small/medium/large (thirds)
- Report IoU per bucket — should be stable

Print all consistency metrics in a clear formatted block.

Save everything to `runs/eval_results.json`.

#### C. Implementation Detail: IoU and Dice Computation

```python
def compute_iou(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Intersection over Union for binary masks.
    
    IoU = |pred ∩ target| / |pred ∪ target|
    
    Edge case: if both pred and target are empty (all zeros),
    return 1.0 (perfect agreement on "nothing here").
    """
    pred_bool = pred > 0
    target_bool = target > 0
    intersection = np.logical_and(pred_bool, target_bool).sum()
    union = np.logical_or(pred_bool, target_bool).sum()
    if union == 0:
        return 1.0  # Both empty — perfect agreement
    return float(intersection) / float(union)

def compute_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Dice coefficient for binary masks.
    
    Dice = 2 * |pred ∩ target| / (|pred| + |target|)
    
    Edge case: same as IoU — both empty → 1.0
    """
    pred_bool = pred > 0
    target_bool = target > 0
    intersection = np.logical_and(pred_bool, target_bool).sum()
    total = pred_bool.sum() + target_bool.sum()
    if total == 0:
        return 1.0
    return float(2 * intersection) / float(total)
```

### File 3: `src/predict.py`

**Command line:**
```bash
python src/predict.py --checkpoint runs/checkpoints/best/model.pt --config configs/config.yaml --split test --threshold_crack 0.35 --threshold_taping 0.50
```

**What it does:**
- Loads best checkpoint
- For each test image (BOTH concepts):
  - For each canonical prompt ("segment crack" AND "segment taping area"):
    - Run inference
    - Apply concept-specific threshold
    - **Resize mask to ORIGINAL image size** (not 352×352) using nearest-neighbor interpolation
    - Convert to uint8 with values {0, 255}
    - Save as single-channel PNG
    - Filename: `{image_id}__{prompt_slug}.png`
      - `image_id` = filename stem of the source image (without extension)
      - `prompt_slug` = prompt with spaces replaced by underscores
      - Separator is DOUBLE underscore `__`
      - Example: `IMG_001__segment_crack.png`

- Output directory: `predictions/`

- At the end, run verification:
  ```python
  # Verify 3 random prediction files
  for path in random.sample(prediction_files, min(3, len(prediction_files))):
      img = np.array(Image.open(path))
      assert img.ndim == 2, f"Not single-channel: {path}"
      assert set(np.unique(img)).issubset({0, 255}), f"Values not {{0,255}}: {path}"
      print(f"✓ {path.name}: shape={img.shape}, values={np.unique(img)}")
  ```

- Print summary:
  ```
  Predictions saved to predictions/
  Total images: XX
  Total masks: XX
  Average inference time: XX ms/image
  ```

**Critical: the original image size.**
The model runs at 352×352 internally, but the output masks must match the source image dimensions. So after getting the 352×352 prediction, resize it:
```python
# Get original size from the source image
original_image = Image.open(image_path)
original_size = original_image.size  # (width, height)

# Resize prediction mask from 352×352 to original size
# Use cv2.resize with INTER_NEAREST (not bilinear!)
mask_original_size = cv2.resize(
    mask_352, 
    (original_size[0], original_size[1]),  # cv2 uses (width, height)
    interpolation=cv2.INTER_NEAREST
)
```

### File 4: `src/viz.py`

**Command line:**
```bash
python src/viz.py --checkpoint runs/checkpoints/best/model.pt --config configs/config.yaml --num_examples 4
```

**What it does:**
For each concept (crack, taping):
1. Run inference on ALL test images
2. Compute IoU for each
3. Select the `num_examples // 2` best (highest IoU) and worst (lowest IoU) images
4. For each selected image, generate a **triptych**:

```
┌──────────────────┬──────────────────┬──────────────────┐
│   Original        │   Ground Truth   │   Prediction     │
│                   │  (green overlay) │  (red overlay)   │
│                   │                  │                  │
│   [raw image]     │  [image + green  │  [image + red    │
│                   │   mask overlay]  │   mask overlay]  │
└──────────────────┴──────────────────┴──────────────────┘
            Title: "crack — IoU: 0.723 — Good prediction"
```

**Implementation:**
- Use matplotlib with 1 row, 3 columns per triptych
- Left panel: original image
- Middle panel: original image with ground truth mask overlaid in semi-transparent green (alpha=0.4)
- Right panel: original image with predicted mask overlaid in semi-transparent red (alpha=0.4)
- Title above the triptych showing: concept, prompt used, IoU score, and "Good" or "Failure"
- Figure size: ~15 inches wide, ~5 inches tall (good for reports)
- Save as PNG at 150 DPI to `report/figures/`
- Filenames: `crack_good_1.png`, `crack_good_2.png`, `crack_bad_1.png`, `crack_bad_2.png`, `taping_good_1.png`, etc.

**Also generate one summary grid** (`report/figures/summary_grid.png`):
- 4 rows × 3 columns showing 4 selected examples (2 good from different concepts, 2 bad)
- This is the single most impactful image in the report

## Code Style

- Module docstrings on every file
- Function docstrings with Args/Returns
- Type hints
- Comments explaining WHY
- `logging` module
- `argparse` for CLI
- `tqdm` for progress bars
- `pathlib.Path` for paths
- Nicely formatted table output using string formatting or `tabulate` if installed
