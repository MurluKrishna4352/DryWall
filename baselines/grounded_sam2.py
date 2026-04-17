# This script runs on Google Colab ONLY — requires ~8GB VRAM
"""
Grounded-SAM-2 baseline.

Pipeline per image:
  1. Grounding DINO (SwinT) → bounding boxes from text prompt
  2. SAM 2 (hiera_small) → masks from bounding boxes
  3. Union all instance masks → single binary mask
  4. Compute IoU + Dice vs ground truth

Install on Colab before running:
    pip install groundingdino-py
    pip install git+https://github.com/facebookresearch/segment-anything-2.git

Usage (Colab):
    python baselines/grounded_sam2.py --data_root data/processed --split test
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

try:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm
    from groundingdino.util.inference import load_model as load_gdino, predict as gdino_predict
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError as e:
    print(f"\nMissing dependency: {e}")
    print("This baseline requires groundingdino and segment-anything-2 packages.")
    print("Run on Google Colab with:")
    print("  pip install groundingdino-py")
    print("  pip install git+https://github.com/facebookresearch/segment-anything-2.git")
    sys.exit(1)

from src.eval import compute_dice, compute_iou
from src.prompt_bank import CANONICAL_PROMPTS

CONCEPTS = ("crack", "taping")

# Grounding DINO defaults — adjust confidence per dataset
GDINO_BOX_THRESHOLD = 0.30
GDINO_TEXT_THRESHOLD = 0.25


def load_gdino_model(device):
    """
    Load SwinT Grounding DINO (smallest variant).
    Config and weights are expected at the standard groundingdino install paths.
    """
    import groundingdino
    gdino_root = Path(groundingdino.__file__).parent
    config = gdino_root / "config" / "GroundingDINO_SwinT_OGC.py"
    weights = Path("weights/groundingdino_swint_ogc.pth")

    if not weights.exists():
        logger.error(
            "Grounding DINO weights not found at %s. "
            "Download from: https://github.com/IDEA-Research/GroundingDINO/releases",
            weights,
        )
        sys.exit(1)

    model = load_gdino(str(config), str(weights), device=str(device))
    return model


def load_sam2_predictor(device):
    """
    Load SAM 2 hiera_small (smallest SAM 2 variant).
    """
    sam2_checkpoint = Path("weights/sam2_hiera_small.pt")
    sam2_config = "sam2_hiera_s.yaml"

    if not sam2_checkpoint.exists():
        logger.error(
            "SAM 2 weights not found at %s. "
            "Download from: https://github.com/facebookresearch/segment-anything-2/releases",
            sam2_checkpoint,
        )
        sys.exit(1)

    sam2 = build_sam2(sam2_config, str(sam2_checkpoint), device=device)
    return SAM2ImagePredictor(sam2)


def boxes_to_binary_mask(
    sam_predictor: "SAM2ImagePredictor",
    image_np: np.ndarray,
    boxes: np.ndarray,
    target_hw: tuple[int, int],
) -> np.ndarray:
    """
    Feed bounding boxes into SAM 2, union all instance masks.

    Args:
        sam_predictor: SAM2ImagePredictor
        image_np: HxWx3 uint8 RGB image
        boxes: Nx4 float array in xyxy pixel coords, or empty array
        target_hw: (H, W) of the ground-truth mask for final resize

    Returns:
        binary mask, shape target_hw, dtype bool
    """
    H, W = target_hw
    if boxes.shape[0] == 0:
        return np.zeros((H, W), dtype=bool)

    sam_predictor.set_image(image_np)
    input_boxes = torch.from_numpy(boxes).to(sam_predictor.device)

    masks, _, _ = sam_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False,
    )

    # masks shape: (N, 1, H_sam, W_sam) or (1, H_sam, W_sam)
    if masks.ndim == 4:
        union = masks.squeeze(1).any(axis=0)
    else:
        union = masks.any(axis=0)

    union_np = union.cpu().numpy().astype(np.uint8) * 255
    resized = cv2.resize(union_np, (W, H), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def eval_concept(
    gdino_model,
    sam_predictor,
    device,
    images_dir: Path,
    masks_dir: Path,
    concept: str,
) -> list[dict]:
    canonical = CANONICAL_PROMPTS[concept]
    image_paths = sorted(images_dir.glob("*"))
    mask_stems = {p.stem: p for p in masks_dir.glob("*.png")}
    results = []

    for img_path in tqdm(image_paths, desc=f"Grounded-SAM-2 [{concept}]"):
        if img_path.stem not in mask_stems:
            logger.warning("No mask for %s — skipping", img_path.name)
            continue

        image_pil = Image.open(img_path).convert("RGB")
        image_np = np.array(image_pil)
        orig_h, orig_w = image_np.shape[:2]

        mask_arr = np.array(Image.open(mask_stems[img_path.stem]).convert("L"))
        target = (mask_arr > 127).astype(bool)

        # Grounding DINO: prompt → boxes
        boxes, logits, phrases = gdino_predict(
            model=gdino_model,
            image=image_pil,
            caption=canonical,
            box_threshold=GDINO_BOX_THRESHOLD,
            text_threshold=GDINO_TEXT_THRESHOLD,
            device=str(device),
        )

        # Convert normalised cx/cy/w/h → pixel xyxy
        if len(boxes) > 0:
            boxes_np = boxes.numpy()
            cx, cy, w, h = boxes_np[:, 0], boxes_np[:, 1], boxes_np[:, 2], boxes_np[:, 3]
            x1 = (cx - w / 2) * orig_w
            y1 = (cy - h / 2) * orig_h
            x2 = (cx + w / 2) * orig_w
            y2 = (cy + h / 2) * orig_h
            xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
        else:
            logger.debug("No boxes found for %s — using blank mask", img_path.name)
            xyxy = np.zeros((0, 4), dtype=np.float32)

        pred_mask = boxes_to_binary_mask(sam_predictor, image_np, xyxy, (orig_h, orig_w))

        results.append({
            "image_id": img_path.stem,
            "n_boxes": int(len(xyxy)),
            "canonical_iou": round(compute_iou(pred_mask, target), 4),
            "canonical_dice": round(compute_dice(pred_mask, target), 4),
        })

    return results


def _print_table(results_by_concept: dict) -> None:
    cols = ["Concept", "IoU", "Dice", "N"]
    widths = [9, 7, 7, 5]

    def hline():
        return "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def row(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    print("\nGROUNDED-SAM-2 RESULTS")
    print(hline())
    print(row(cols))
    print(hline())
    all_ious, all_dices = [], []
    for concept, results in results_by_concept.items():
        ious = [r["canonical_iou"] for r in results]
        dices = [r["canonical_dice"] for r in results]
        all_ious.extend(ious)
        all_dices.extend(dices)
        print(row([concept, f"{np.mean(ious):.3f}", f"{np.mean(dices):.3f}", str(len(results))]))
    print(hline())
    print(row(["OVERALL", f"{np.mean(all_ious):.3f}", f"{np.mean(all_dices):.3f}", str(len(all_ious))]))
    print(hline())


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounded-SAM-2 baseline (Colab only)")
    parser.add_argument("--data_root", required=True, help="Path to data/processed")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Device: %s | Split: %s", device, args.split)

    gdino_model = load_gdino_model(device)
    sam_predictor = load_sam2_predictor(device)

    data_root = Path(args.data_root)
    results_by_concept: dict[str, list[dict]] = {}

    for concept in CONCEPTS:
        images_dir = data_root / concept / args.split / "images"
        masks_dir = data_root / concept / args.split / "masks"
        results_by_concept[concept] = eval_concept(
            gdino_model, sam_predictor, device, images_dir, masks_dir, concept
        )

    _print_table(results_by_concept)

    def _agg(results: list[dict]) -> dict:
        ious = [r["canonical_iou"] for r in results]
        dices = [r["canonical_dice"] for r in results]
        return {
            "mean_iou": round(float(np.mean(ious)), 4),
            "mean_dice": round(float(np.mean(dices)), 4),
            "n_images": len(results),
        }

    out = {
        "baseline": "grounded_sam2",
        "gdino_model": "SwinT",
        "sam2_model": "hiera_small",
        "split": args.split,
        "box_threshold": GDINO_BOX_THRESHOLD,
        "text_threshold": GDINO_TEXT_THRESHOLD,
        "concepts": {c: _agg(results_by_concept[c]) for c in CONCEPTS},
    }

    out_path = Path("runs/grounded_sam2_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()
