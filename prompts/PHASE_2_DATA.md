# PHASE 2: Data Download & Preparation
# Paste this into Claude Code after Phase 1 is complete and verified

## Context Reminder

We're building a CLIPSeg fine-tuning pipeline for drywall segmentation. Phase 1 created the project scaffold. Now we need the data pipeline.

Two Roboflow datasets:
- Dataset 1 (Taping areas): https://universe.roboflow.com/objectdetect-pu6rn/drywall-join-detect → concept key: "taping"
- Dataset 2 (Cracks): https://universe.roboflow.com/fyp-ny1jt/cracks-3ii36 → concept key: "crack"

## What To Build In This Phase

Two scripts in `data/`:

### File 1: `data/download_data.py`

**Command line:**
```bash
python data/download_data.py --api_key YOUR_ROBOFLOW_KEY
```

**What it does:**
- Uses the `roboflow` Python package to download both datasets
- Downloads in **COCO Segmentation** format (this gives us COCO JSON with polygon annotations)
- Saves to `data/raw/taping/` and `data/raw/cracks/`
- If data already exists in those folders, prints "Already downloaded, skipping" and exits
- Prints summary after download: number of images per split for each dataset

**Important details:**
- The Roboflow API key should be passed via `--api_key` argument, NOT hardcoded
- Add a comment at the top explaining how to get a free API key: "Sign up at https://app.roboflow.com, go to Settings → API Keys"
- Use `roboflow` package's Python API. The typical usage is:
  ```python
  from roboflow import Roboflow
  rf = Roboflow(api_key="...")
  project = rf.workspace("workspace-name").project("project-name")
  version = project.version(N)
  dataset = version.download("coco-segmentation", location="data/raw/...")
  ```
- You'll need to figure out the correct workspace name, project name, and version number from the URLs. If unsure, add comments explaining what to adjust.
- Handle the case where Roboflow download fails (network error) gracefully with a try/except and clear error message.

### File 2: `data/prepare_data.py`

**Command line:**
```bash
python data/prepare_data.py --visualize
```

**What it does:**

1. Reads the COCO JSON annotation files from `data/raw/cracks/` and `data/raw/taping/` (each split has its own `_annotations.coco.json` file)

2. For each image in each split:
   - Creates a blank black mask (numpy zeros, same height × width as the image, dtype uint8)
   - Finds all annotations for that image in the COCO JSON
   - For each annotation: draws the segmentation polygon(s) as filled white (255) on the mask
   - If annotation uses RLE format instead of polygon, decode it
   - If an image has multiple annotations (multiple crack instances), union them all into one mask
   - If an image has zero annotations, save an all-black mask (it's a negative example)
   - Saves the mask as a single-channel PNG

3. Outputs to this structure:
```
data/processed/
├── cracks/
│   ├── train/
│   │   ├── images/   ← copy or symlink original images here
│   │   └── masks/    ← generated binary masks
│   ├── val/
│   │   ├── images/
│   │   └── masks/
│   └── test/
│       ├── images/
│       └── masks/
└── taping/
    ├── train/
    │   ├── images/
    │   └── masks/
    ├── val/
    │   ├── images/
    │   └── masks/
    └── test/
        ├── images/
        └── masks/
```

4. **If a dataset only has train and valid splits (no test):** Split the valid set 50/50 into val and test. Do this deterministically by sorting filenames alphabetically and taking the first half as val, second half as test. Document this in a comment.

5. **Mask filenames** must match image filenames but with `.png` extension (even if the image is `.jpg`). Example: image `IMG_001.jpg` → mask `IMG_001.png`

6. Prints a summary table:
```
Dataset  | Split | Images | Masks | Avg mask coverage
---------|-------|--------|-------|------------------
cracks   | train | 450    | 450   | 3.2%
cracks   | val   | 65     | 65    | 2.8%
cracks   | test  | 65     | 65    | 3.1%
taping   | train | 380    | 380   | 12.5%
...
```

7. **`--visualize` flag:** When passed, creates `data/sanity_check/` with 5 random images per concept per split. Each sanity check image is a side-by-side: original image on the left, mask overlaid in semi-transparent green on the right. This is for visual verification that masks align correctly.

**Critical implementation details:**

- Use `pycocotools` for COCO JSON parsing and mask decoding
- Use `cv2.fillPoly()` for drawing polygon masks — it handles complex polygons correctly
- Mask must be EXACTLY the same spatial dimensions as the source image (height × width)
- Final mask values must be EXACTLY 0 and 255 (not 0 and 1, not 0.0 and 1.0)
- Copy images to the processed folder (don't just reference raw — keeps things self-contained)
- Use `pathlib.Path` for all path operations
- Handle edge cases:
  - COCO annotations with multiple polygon segments per annotation (multi-part objects) — draw all segments
  - Images referenced in JSON but file doesn't exist — log warning, skip
  - Annotations with empty segmentation lists — treat as negative (all-black mask)

## Code Style

- Module docstring at top explaining purpose
- Functions with docstrings, type hints, Args/Returns
- Comments on non-obvious lines explaining WHY
- Use `logging` module, not bare `print()`
- Use `argparse` for CLI
- Use `tqdm` for progress bars during processing
