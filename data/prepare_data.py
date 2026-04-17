"""
Convert raw Roboflow COCO-segmentation downloads into binary mask PNG files.

Reads COCO JSON annotation files from datasets/, draws polygon or RLE
segmentation annotations as filled white regions on black masks, and writes
the results (plus copies of the source images) to data/processed/.
Optionally generates side-by-side sanity-check visualisations.
"""

# ---------------------------------------------------------------------------
# Imports — stdlib
# ---------------------------------------------------------------------------
import argparse
import json
import logging
import random
import shutil
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Imports — third-party
# ---------------------------------------------------------------------------
import cv2
import numpy as np
from pycocotools import mask as coco_mask_utils  # RLE decode
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — derived from project layout, not magic literals
# ---------------------------------------------------------------------------

# Where the raw datasets live (downloaded manually or via download_data.py)
RAW_ROOT = Path("datasets")

# Output root for processed images + masks
PROCESSED_ROOT = Path("data/processed")

# Sanity-check output folder (only written when --visualize is passed)
SANITY_ROOT = Path("data/sanity_check")

# Roboflow uses "valid" as the split name; we normalise it to "val" in output
SPLIT_RENAME = {"valid": "val"}

# How many images to sample per concept × split for the sanity check
SANITY_SAMPLES = 5

# Concept → raw sub-folder mapping (folder names inside datasets/)
CONCEPTS: dict[str, str] = {
    "crack":  "cracks",
    "taping": "joints",
}


# ---------------------------------------------------------------------------
# COCO helpers
# ---------------------------------------------------------------------------

def load_coco_json(json_path: Path) -> dict[str, Any]:
    """
    Load and return a COCO annotation JSON file.

    Args:
        json_path: Absolute path to *_annotations.coco.json*.

    Returns:
        Parsed dict with keys: 'images', 'annotations', 'categories'.
    """
    with open(json_path, "r") as fh:
        return json.load(fh)


def build_annotation_index(coco: dict[str, Any]) -> dict[int, list[dict]]:
    """
    Build a mapping from image_id → list of annotation dicts.

    This avoids an O(N×M) scan when matching annotations to images.

    Args:
        coco: Parsed COCO JSON dict.

    Returns:
        Dict mapping each image_id to its list of annotation records.
    """
    index: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        img_id = ann["image_id"]
        index.setdefault(img_id, []).append(ann)
    return index


def draw_mask(
    annotations: list[dict],
    height: int,
    width: int,
) -> np.ndarray:
    """
    Render all segmentation annotations for one image into a binary mask.

    Supports polygon, RLE (run-length encoding), and bounding-box fallback.
    Multiple annotation instances are unioned into a single mask — all
    foreground pixels end up as 255, background as 0.

    Args:
        annotations: List of COCO annotation dicts for one image.
        height:      Image height in pixels.
        width:       Image width in pixels.

    Returns:
        uint8 numpy array of shape (height, width), values in {0, 255}.
    """
    # Start with an all-black canvas
    mask = np.zeros((height, width), dtype=np.uint8)

    for ann in annotations:
        seg = ann.get("segmentation")

        # ---- Polygon format: [[x1,y1,x2,y2,...], ...] -------------------
        if isinstance(seg, list) and len(seg) > 0:
            for polygon in seg:
                # Each polygon is a flat list [x1, y1, x2, y2, ...].
                # Reshape to (N, 1, 2) as required by cv2.fillPoly.
                pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(mask, [pts], color=255)

        # ---- RLE format: {"counts": ..., "size": [H, W]} ----------------
        elif isinstance(seg, dict):
            # pycocotools.mask.decode expects {"counts": ..., "size": [H, W]}
            # Some exports use uncompressed RLE (counts as list); convert to
            # compressed RLE (counts as bytes string) if needed.
            if isinstance(seg.get("counts"), list):
                compressed = coco_mask_utils.frPyObjects(seg, height, width)
            else:
                compressed = seg
            decoded = coco_mask_utils.decode(compressed)  # shape: (H, W), values {0,1}
            mask = np.where(decoded.astype(bool), np.uint8(255), mask)

        # ---- Bbox fallback: empty segmentation but bbox present ----------
        # Some datasets (e.g. bounding-box detection exports) have no polygon
        # data. We fill the bounding box rectangle as a coarse mask.
        elif isinstance(seg, list) and len(seg) == 0 and ann.get("bbox"):
            x, y, w, h = [int(v) for v in ann["bbox"]]
            # Clamp to image boundaries to avoid out-of-range writes
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(width, x + w), min(height, y + h)
            mask[y1:y2, x1:x2] = 255

        else:
            log.warning("Unknown segmentation format (type=%s) — skipping annotation id=%s",
                        type(seg).__name__, ann.get("id"))

    return mask


# ---------------------------------------------------------------------------
# Split helpers
# ---------------------------------------------------------------------------

def find_splits(raw_concept_dir: Path) -> list[str]:
    """
    Return the list of split names found inside a raw concept directory.

    Roboflow always creates at least 'train' and 'valid'; 'test' is optional.

    Args:
        raw_concept_dir: e.g. data/raw/cracks/

    Returns:
        List of split folder names that actually exist (e.g. ['train', 'valid']).
    """
    known = {"train", "valid", "test"}
    return [d.name for d in sorted(raw_concept_dir.iterdir())
            if d.is_dir() and d.name in known]


def split_valid_into_val_test(
    image_records: list[dict],
) -> tuple[list[dict], list[dict]]:
    """
    Deterministically split image records from 'valid' into val and test halves.

    Used when the dataset has no dedicated test split. We sort alphabetically by
    filename and take the first half as val, second half as test — this is
    reproducible without needing a seed.

    Args:
        image_records: List of COCO image dicts for the 'valid' split.

    Returns:
        (val_records, test_records) — each roughly half the input.
    """
    # Sort alphabetically by file_name for deterministic, seed-free splitting
    sorted_records = sorted(image_records, key=lambda r: r["file_name"])
    mid = len(sorted_records) // 2
    return sorted_records[:mid], sorted_records[mid:]


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def process_split(
    concept: str,
    split_out: str,             # output split name: "train", "val", or "test"
    image_records: list[dict],  # COCO image dicts to process
    ann_index: dict[int, list[dict]],
    raw_images_dir: Path,       # where raw source images live
    out_dir: Path,              # output root for this concept/split
) -> list[float]:
    """
    Process one (concept, split) combination: copy images + write masks.

    Args:
        concept:        "crack" or "taping".
        split_out:      Output split name ("train", "val", or "test").
        image_records:  COCO image records to process.
        ann_index:      image_id → annotations lookup.
        raw_images_dir: Directory containing the source image files.
        out_dir:        data/processed/<concept>/<split>/

    Returns:
        List of per-image mask coverage values (fraction of pixels that are
        foreground), used to compute the summary table average.
    """
    images_out = out_dir / "images"
    masks_out  = out_dir / "masks"
    images_out.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)

    coverages: list[float] = []

    for img_rec in tqdm(image_records, desc=f"  {concept}/{split_out}", unit="img", leave=False):
        # ---- Locate source image ----------------------------------------
        src_path = raw_images_dir / img_rec["file_name"]
        if not src_path.exists():
            log.warning("Image file not found, skipping: %s", src_path)
            continue

        h = img_rec["height"]
        w = img_rec["width"]

        # ---- Build mask ---------------------------------------------------
        anns = ann_index.get(img_rec["id"], [])
        mask = draw_mask(anns, h, w)

        # ---- Sanity: mask dimensions must match image dimensions ----------
        # cv2.fillPoly works in-plane so this should always hold, but verify.
        assert mask.shape == (h, w), (
            f"Mask shape {mask.shape} != image shape ({h}, {w}) for {src_path.name}"
        )

        # ---- Compute coverage (fraction of foreground pixels) ------------
        coverage = float(mask.sum()) / (255.0 * h * w) if (h * w) > 0 else 0.0
        coverages.append(coverage)

        # ---- Copy source image -------------------------------------------
        dst_img = images_out / src_path.name
        shutil.copy2(src_path, dst_img)

        # ---- Save mask — stem of image filename + .png -------------------
        # Masks always get .png extension, regardless of source image format.
        mask_name = src_path.stem + ".png"
        dst_mask = masks_out / mask_name
        cv2.imwrite(str(dst_mask), mask)

    return coverages


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def create_sanity_checks(
    concept: str,
    split_out: str,
    image_records: list[dict],
    raw_images_dir: Path,
    masks_dir: Path,
    sanity_dir: Path,
) -> None:
    """
    Save side-by-side (image | mask overlay) PNGs for visual inspection.

    Randomly samples up to SANITY_SAMPLES images per concept/split and writes
    them to sanity_dir/<concept>_<split>_<n>.png.

    Args:
        concept:         "crack" or "taping".
        split_out:       Output split name.
        image_records:   Full list of COCO image records for this split.
        raw_images_dir:  Path to source images.
        masks_dir:       Path to already-written binary masks.
        sanity_dir:      Root output directory for sanity check images.
    """
    sanity_dir.mkdir(parents=True, exist_ok=True)

    # Sample without replacement (or use all if fewer than SANITY_SAMPLES)
    samples = random.sample(image_records, min(SANITY_SAMPLES, len(image_records)))

    for idx, img_rec in enumerate(samples):
        src_path = raw_images_dir / img_rec["file_name"]
        mask_path = masks_dir / (src_path.stem + ".png")

        if not src_path.exists() or not mask_path.exists():
            continue

        # Read original image (BGR) and mask (grayscale)
        img_bgr = cv2.imread(str(src_path))
        mask    = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if img_bgr is None or mask is None:
            continue

        # ---- Build overlay: semi-transparent green on foreground ---------
        overlay = img_bgr.copy()
        green_layer = np.zeros_like(img_bgr)
        green_layer[:, :, 1] = 255  # green channel only
        # Where mask is foreground (255), blend 50% green over the image
        fg = mask == 255
        overlay[fg] = cv2.addWeighted(img_bgr, 0.5, green_layer, 0.5, 0)[fg]

        # ---- Stack original and overlay side-by-side ---------------------
        # Ensure both have the same height (should always be true)
        side_by_side = np.hstack([img_bgr, overlay])

        out_path = sanity_dir / f"{concept}_{split_out}_{idx + 1}.png"
        cv2.imwrite(str(out_path), side_by_side)

    log.info("  Sanity check images → %s", sanity_dir)


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary(rows: list[tuple]) -> None:
    """
    Print a formatted summary table.

    Args:
        rows: List of (dataset, split, n_images, n_masks, avg_coverage_pct).
    """
    header = f"{'Dataset':<10} | {'Split':<6} | {'Images':>6} | {'Masks':>5} | Avg mask coverage"
    sep    = "-" * len(header)
    log.info("\n%s\n%s", header, sep)
    for dataset, split, n_img, n_mask, avg_cov in rows:
        log.info("%-10s | %-6s | %6d | %5d | %.1f%%", dataset, split, n_img, n_mask, avg_cov * 100)
    log.info(sep)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_concept(
    concept: str,
    raw_sub: str,
    visualize: bool,
    root: Path,
) -> list[tuple]:
    """
    Process all splits for one concept (crack or taping).

    Args:
        concept:   "crack" or "taping".
        raw_sub:   Sub-folder name under data/raw/ (e.g. "cracks").
        visualize: Whether to generate sanity check images.
        root:      Project root directory.

    Returns:
        List of summary row tuples for the print_summary table.
    """
    raw_concept_dir = root / RAW_ROOT / raw_sub
    if not raw_concept_dir.exists():
        log.error("Raw data directory not found: %s\nRun download_data.py first.", raw_concept_dir)
        return []

    found_splits = find_splits(raw_concept_dir)
    log.info("[%s] Found splits: %s", concept, found_splits)

    # Load all splits' COCO data first so we can decide whether to auto-split valid
    split_data: dict[str, tuple[list[dict], dict[int, list[dict]], Path]] = {}
    for split_name in found_splits:
        split_dir  = raw_concept_dir / split_name
        json_path  = split_dir / "_annotations.coco.json"
        images_dir = split_dir  # Roboflow puts images directly inside the split folder

        if not json_path.exists():
            log.warning("No annotation file in %s — skipping split.", split_dir)
            continue

        coco      = load_coco_json(json_path)
        ann_index = build_annotation_index(coco)
        split_data[split_name] = (coco["images"], ann_index, images_dir)

    # ---- Handle missing test split: divide 'valid' 50/50 ----------------
    if "test" not in split_data and "valid" in split_data:
        log.info("[%s] No test split found — splitting 'valid' 50/50 into val + test.", concept)
        valid_images, valid_anns, valid_imgs_dir = split_data.pop("valid")
        val_images, test_images = split_valid_into_val_test(valid_images)
        split_data["val"]  = (val_images,  valid_anns, valid_imgs_dir)
        split_data["test"] = (test_images, valid_anns, valid_imgs_dir)
    elif "valid" in split_data:
        # Rename 'valid' → 'val' in output even when test split exists
        split_data["val"] = split_data.pop("valid")

    # ---- Process each split ---------------------------------------------
    summary_rows: list[tuple] = []
    for split_out, (image_records, ann_index, images_dir) in split_data.items():
        out_dir = root / PROCESSED_ROOT / concept / split_out

        coverages = process_split(
            concept, split_out, image_records, ann_index, images_dir, out_dir
        )

        n = len(coverages)
        avg_cov = float(np.mean(coverages)) if coverages else 0.0
        summary_rows.append((concept, split_out, n, n, avg_cov))

        # ---- Sanity check visualisations ---------------------------------
        if visualize:
            masks_dir  = out_dir / "masks"
            sanity_dir = root / SANITY_ROOT / concept / split_out
            create_sanity_checks(
                concept, split_out, image_records,
                images_dir, masks_dir, sanity_dir
            )

    return summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare binary segmentation masks from raw Roboflow COCO downloads.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python data/prepare_data.py\n"
            "  python data/prepare_data.py --visualize\n"
            "  python data/prepare_data.py --root /path/to/project"
        ),
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate side-by-side sanity check images in data/sanity_check/.",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Project root directory (default: current working directory).",
    )
    return parser.parse_args()


def main() -> None:
    args   = parse_args()
    root   = Path(args.root).resolve()

    log.info("Project root: %s", root)
    log.info("Output root:  %s", root / PROCESSED_ROOT)

    all_rows: list[tuple] = []

    for concept, raw_sub in CONCEPTS.items():
        rows = process_concept(concept, raw_sub, args.visualize, root)
        all_rows.extend(rows)

    # ---- Print summary table --------------------------------------------
    if all_rows:
        # Sort: concept first, then split order
        split_order = {"train": 0, "val": 1, "test": 2}
        all_rows.sort(key=lambda r: (r[0], split_order.get(r[1], 99)))
        print_summary(all_rows)
    else:
        log.warning("No data was processed. Check that download_data.py ran successfully.")

    log.info("Done. Processed data is in: %s", root / PROCESSED_ROOT)
    if args.visualize:
        log.info("Sanity check images are in: %s", root / SANITY_ROOT)


if __name__ == "__main__":
    main()
