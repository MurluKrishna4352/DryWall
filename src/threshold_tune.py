"""
Per-concept threshold tuning on the validation set.

Sweeps thresholds in the range specified by the config and picks the one
maximising F1 for each concept.  Must be run before eval.py and predict.py so
their --threshold_crack / --threshold_taping arguments are well-calibrated.

Usage:
    python src/threshold_tune.py \
        --checkpoint runs/checkpoints/best \
        --config configs/config.yaml
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm

from src.inference import load_model_and_processor, run_inference
from src.prompt_bank import CANONICAL_PROMPTS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def compute_f1(pred: np.ndarray, target: np.ndarray) -> float:
    """
    F1 = 2*TP / (2*TP + FP + FN).  Both-empty edge case → 1.0.

    Args:
        pred: boolean array
        target: boolean array, same shape

    Returns:
        Scalar F1 in [0, 1]
    """
    tp = np.logical_and(pred, target).sum()
    fp = np.logical_and(pred, ~target).sum()
    fn = np.logical_and(~pred, target).sum()
    denom = 2 * tp + fp + fn
    return 1.0 if denom == 0 else float(2 * tp) / float(denom)


def tune_concept(
    model,
    processor,
    device: torch.device,
    images_dir: Path,
    masks_dir: Path,
    concept: str,
    thresholds: list[float],
) -> tuple[float, float]:
    """
    Find the threshold maximising mean F1 on the validation images for one concept.

    Args:
        model: CLIPSeg in eval mode
        processor: CLIPSegProcessor
        device: torch device
        images_dir: path to val/images for this concept
        masks_dir: path to val/masks for this concept
        concept: "crack" or "taping"
        thresholds: list of candidate threshold values

    Returns:
        (best_threshold, best_f1)
    """
    prompt = CANONICAL_PROMPTS[concept]
    image_paths = sorted(images_dir.glob("*"))
    mask_stems = {p.stem: p for p in masks_dir.glob("*.png")}

    prob_maps: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for img_path in tqdm(image_paths, desc=f"Inference [{concept}]"):
        if img_path.stem not in mask_stems:
            logger.warning("No mask for %s — skipping", img_path.name)
            continue

        image = Image.open(img_path).convert("RGB")
        prob_maps.append(run_inference(model, processor, image, prompt, device))

        mask = np.array(Image.open(mask_stems[img_path.stem]).convert("L"))
        # Resize to 352×352 to match model output resolution
        target = cv2.resize(
            (mask > 127).astype(np.uint8), (352, 352), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        targets.append(target)

    if not prob_maps:
        logger.warning("No valid samples found for concept=%s", concept)
        return 0.5, 0.0

    best_thresh, best_f1 = 0.5, 0.0
    for thresh in thresholds:
        f1_vals = [compute_f1(p >= thresh, t) for p, t in zip(prob_maps, targets)]
        mean_f1 = float(np.mean(f1_vals))
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_thresh = thresh

    return best_thresh, best_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune per-concept thresholds on val set")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory with model.pt")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Device: %s", device)

    model, processor = load_model_and_processor(Path(args.checkpoint), config, device)

    data_root = Path(config["data"]["train_dir"])
    t_range = config["evaluation"]["threshold_search_range"]
    n_steps = config["evaluation"]["threshold_search_steps"]
    thresholds = list(np.linspace(t_range[0], t_range[1], n_steps))
    logger.info("Sweeping %d thresholds from %.2f to %.2f", n_steps, t_range[0], t_range[1])

    results: dict[str, dict] = {}
    for concept in ("crack", "taping"):
        images_dir = data_root / concept / "val" / "images"
        masks_dir = data_root / concept / "val" / "masks"
        best_thresh, best_f1 = tune_concept(
            model, processor, device, images_dir, masks_dir, concept, thresholds
        )
        results[concept] = {
            "threshold": round(float(best_thresh), 4),
            "f1": round(float(best_f1), 4),
        }

    # Formatted table
    print("\nThreshold tuning results (on validation set):")
    print(f"{'Concept':<10} {'Best Thresh':>12} {'Best F1':>10}")
    print("-" * 35)
    for concept, r in results.items():
        print(f"{concept:<10} {r['threshold']:>12.2f} {r['f1']:>10.4f}")

    crack_t = results["crack"]["threshold"]
    taping_t = results["taping"]["threshold"]
    print(f"\nUse in predict.py:")
    print(
        f"  python src/predict.py "
        f"--threshold_crack {crack_t:.2f} --threshold_taping {taping_t:.2f}"
    )

    out_path = Path("runs/threshold_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()
