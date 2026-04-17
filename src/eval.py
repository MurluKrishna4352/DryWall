"""
Comprehensive evaluation: correctness and consistency metrics.

Correctness — IoU and Dice with canonical prompt, plus per-prompt breakdown.
Consistency — prompt paraphrase stability, cross-concept specificity,
               scene robustness by brightness / mask coverage.

Results are saved to runs/eval_results.json.

Usage:
    python src/eval.py \
        --checkpoint runs/checkpoints/best \
        --config configs/config.yaml \
        --split test \
        --threshold_crack 0.35 \
        --threshold_taping 0.50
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
from src.prompt_bank import CANONICAL_PROMPTS, PROMPT_BANK

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CONCEPTS = ("crack", "taping")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_iou(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Intersection over Union for binary masks.

    Edge case: both empty → 1.0 (perfect agreement on "nothing here").
    """
    pred_b = pred > 0
    target_b = target > 0
    intersection = np.logical_and(pred_b, target_b).sum()
    union = np.logical_or(pred_b, target_b).sum()
    return 1.0 if union == 0 else float(intersection) / float(union)


def compute_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Dice coefficient for binary masks.

    Edge case: both empty → 1.0.
    """
    pred_b = pred > 0
    target_b = target > 0
    intersection = np.logical_and(pred_b, target_b).sum()
    total = pred_b.sum() + target_b.sum()
    return 1.0 if total == 0 else float(2 * intersection) / float(total)


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def eval_concept(
    model,
    processor,
    device: torch.device,
    images_dir: Path,
    masks_dir: Path,
    concept: str,
    threshold: float,
    all_prompts: list[str],
    canonical_prompt: str,
) -> list[dict]:
    """
    Run inference on all images of one concept with every prompt.

    Returns a list of per-image result dicts containing correctness metrics,
    per-prompt metrics, pairwise IoU values, and scene features.

    Args:
        model: CLIPSeg in eval mode
        processor: CLIPSegProcessor
        device: torch device
        images_dir: path to {split}/images for this concept
        masks_dir: path to {split}/masks for this concept
        concept: "crack" or "taping"
        threshold: binarisation threshold for this concept
        all_prompts: all prompts for this concept
        canonical_prompt: canonical prompt (subset of all_prompts)

    Returns:
        list of dicts, one per image
    """
    image_paths = sorted(images_dir.glob("*"))
    mask_stems = {p.stem: p for p in masks_dir.glob("*.png")}

    results: list[dict] = []
    for img_path in tqdm(image_paths, desc=f"Eval [{concept}]"):
        if img_path.stem not in mask_stems:
            logger.warning("No mask for %s — skipping", img_path.name)
            continue

        image = Image.open(img_path).convert("RGB")

        # Ground truth at model resolution
        mask_arr = np.array(Image.open(mask_stems[img_path.stem]).convert("L"))
        target = cv2.resize(
            (mask_arr > 127).astype(np.uint8), (352, 352), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

        # Run all prompts, threshold immediately to save memory
        binary_masks: dict[str, np.ndarray] = {}
        for prompt in all_prompts:
            prob = run_inference(model, processor, image, prompt, device)
            binary_masks[prompt] = prob >= threshold

        # Correctness with canonical prompt
        canon_mask = binary_masks[canonical_prompt]
        canonical_iou = compute_iou(canon_mask, target)
        canonical_dice = compute_dice(canon_mask, target)

        # Per-prompt metrics
        per_prompt: dict[str, dict] = {}
        for prompt, mask in binary_masks.items():
            per_prompt[prompt] = {
                "iou": compute_iou(mask, target),
                "dice": compute_dice(mask, target),
            }

        # Pairwise IoU between all prompt masks (prompt consistency)
        pairwise_ious: list[float] = []
        prompt_list = list(binary_masks.keys())
        for i in range(len(prompt_list)):
            for j in range(i + 1, len(prompt_list)):
                pairwise_ious.append(
                    compute_iou(binary_masks[prompt_list[i]], binary_masks[prompt_list[j]])
                )

        # Scene features for robustness analysis
        img_arr = np.array(image)
        results.append({
            "image_id": img_path.stem,
            "image_path": str(img_path),
            "mask_path": str(mask_stems[img_path.stem]),
            "canonical_iou": canonical_iou,
            "canonical_dice": canonical_dice,
            "per_prompt": per_prompt,
            "pairwise_ious": pairwise_ious,
            "brightness": float(img_arr.mean()),
            "mask_coverage": float(target.mean()),
        })

    return results


def cross_concept_fp_rate(
    model,
    processor,
    device: torch.device,
    images_dir: Path,
    wrong_prompts: list[str],
    wrong_threshold: float,
) -> float:
    """
    Mean fraction of pixels falsely predicted positive under wrong-concept prompts.

    Lower is better — a well-trained model should produce near-zero activations
    when asked for a concept that is not present.

    Args:
        images_dir: test images for the subject concept
        wrong_prompts: all prompts for the OTHER concept
        wrong_threshold: threshold tuned for the wrong concept

    Returns:
        Mean false-positive rate in [0, 1]
    """
    image_paths = sorted(images_dir.glob("*"))
    fp_rates: list[float] = []
    for img_path in tqdm(image_paths, desc="Cross-concept FP"):
        image = Image.open(img_path).convert("RGB")
        for prompt in wrong_prompts:
            prob = run_inference(model, processor, image, prompt, device)
            binary = prob >= wrong_threshold
            fp_rates.append(float(binary.mean()))
    return float(np.mean(fp_rates)) if fp_rates else 0.0


# ---------------------------------------------------------------------------
# Scene robustness
# ---------------------------------------------------------------------------

def scene_robustness(results: list[dict]) -> dict:
    """
    Bucket images by brightness and mask coverage into low/mid/high thirds.
    Reports mean IoU per bucket to check if model quality is scene-dependent.

    Args:
        results: per-image result dicts from eval_concept

    Returns:
        dict with 'by_brightness' and 'by_coverage', each with low/mid/high keys
    """
    if not results:
        return {}

    brightness = [r["brightness"] for r in results]
    coverage = [r["mask_coverage"] for r in results]
    ious = [r["canonical_iou"] for r in results]

    def bucket(values: list[float], ious: list[float]) -> dict:
        p33, p67 = float(np.percentile(values, 33)), float(np.percentile(values, 67))
        low = [iou for v, iou in zip(values, ious) if v <= p33]
        mid = [iou for v, iou in zip(values, ious) if p33 < v <= p67]
        high = [iou for v, iou in zip(values, ious) if v > p67]
        return {
            "low": round(float(np.mean(low)), 4) if low else None,
            "mid": round(float(np.mean(mid)), 4) if mid else None,
            "high": round(float(np.mean(high)), 4) if high else None,
            "n": {"low": len(low), "mid": len(mid), "high": len(high)},
        }

    return {
        "by_brightness": bucket(brightness, ious),
        "by_coverage": bucket(coverage, ious),
    }


# ---------------------------------------------------------------------------
# Printing helpers
# ---------------------------------------------------------------------------

def _hline(widths: list[int]) -> str:
    return "+" + "+".join("-" * (w + 2) for w in widths) + "+"


def _row(cells: list[str], widths: list[int]) -> str:
    return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"


def print_correctness_table(results_by_concept: dict[str, list[dict]]) -> None:
    cols = ["Concept", "Prompt", "IoU", "Dice", "N images"]
    widths = [9, 22, 7, 7, 8]
    print("\nCORRECTNESS METRICS")
    print(_hline(widths))
    print(_row(cols, widths))
    print(_hline(widths))

    all_ious, all_dices = [], []
    for concept, results in results_by_concept.items():
        ious = [r["canonical_iou"] for r in results]
        dices = [r["canonical_dice"] for r in results]
        all_ious.extend(ious)
        all_dices.extend(dices)
        print(_row([
            concept,
            CANONICAL_PROMPTS[concept],
            f"{np.mean(ious):.3f}",
            f"{np.mean(dices):.3f}",
            str(len(results)),
        ], widths))

    print(_hline(widths))
    print(_row([
        "OVERALL", "(mean)",
        f"{np.mean(all_ious):.3f}",
        f"{np.mean(all_dices):.3f}",
        str(len(all_ious)),
    ], widths))
    print(_hline(widths))


def print_per_prompt_table(results_by_concept: dict[str, list[dict]]) -> None:
    cols = ["Concept", "Prompt", "IoU", "Dice"]
    widths = [9, 32, 7, 7]
    print("\nPER-PROMPT BREAKDOWN")
    print(_hline(widths))
    print(_row(cols, widths))
    print(_hline(widths))

    for concept, results in results_by_concept.items():
        prompts = list(results[0]["per_prompt"].keys()) if results else []
        for prompt in prompts:
            ious = [r["per_prompt"][prompt]["iou"] for r in results]
            dices = [r["per_prompt"][prompt]["dice"] for r in results]
            print(_row([concept, prompt, f"{np.mean(ious):.3f}", f"{np.mean(dices):.3f}"], widths))
        print(_hline(widths))


def print_consistency(
    results_by_concept: dict[str, list[dict]],
    fp_rates: dict[str, float],
    robustness: dict[str, dict],
) -> None:
    print("\nCONSISTENCY METRICS")
    print("-" * 50)

    # Prompt paraphrase stability
    all_pairwise: list[float] = []
    for results in results_by_concept.values():
        for r in results:
            all_pairwise.extend(r["pairwise_ious"])
    print(f"  Prompt Paraphrase Stability")
    print(f"    Mean Pairwise IoU = {np.mean(all_pairwise):.3f}")
    print(f"    (higher = model is insensitive to prompt phrasing)")

    # Cross-concept specificity
    print(f"\n  Cross-Concept Specificity")
    for concept, rate in fp_rates.items():
        wrong = [c for c in CONCEPTS if c != concept][0]
        print(f"    {concept} images under {wrong} prompts: FP rate = {rate*100:.2f}%")
    print(f"    (lower = model understands the prompt, not just 'something is here')")

    # Scene robustness
    if robustness:
        print(f"\n  Scene Robustness")
        for concept, rob in robustness.items():
            print(f"    [{concept}]")
            for feature, buckets in rob.items():
                label = "brightness" if "brightness" in feature else "mask coverage"
                low = buckets["low"]
                mid = buckets["mid"]
                high = buckets["high"]
                print(
                    f"      By {label}: "
                    f"low={low:.3f}  mid={mid:.3f}  high={high:.3f}"
                    if all(v is not None for v in [low, mid, high])
                    else f"      By {label}: insufficient data"
                )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CLIPSeg for drywall segmentation")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory with model.pt")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--threshold_crack", type=float, default=0.5)
    parser.add_argument("--threshold_taping", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Device: %s | Split: %s", device, args.split)

    thresholds = {"crack": args.threshold_crack, "taping": args.threshold_taping}
    logger.info("Thresholds: crack=%.2f  taping=%.2f", thresholds["crack"], thresholds["taping"])

    model, processor = load_model_and_processor(Path(args.checkpoint), config, device)

    data_root = Path(config["data"]["train_dir"])

    # --- Correctness + pairwise consistency ---
    results_by_concept: dict[str, list[dict]] = {}
    for concept in CONCEPTS:
        images_dir = data_root / concept / args.split / "images"
        masks_dir = data_root / concept / args.split / "masks"
        results_by_concept[concept] = eval_concept(
            model, processor, device,
            images_dir, masks_dir,
            concept, thresholds[concept],
            PROMPT_BANK[concept], CANONICAL_PROMPTS[concept],
        )
        logger.info("%s: %d images evaluated", concept, len(results_by_concept[concept]))

    print_correctness_table(results_by_concept)
    print_per_prompt_table(results_by_concept)

    # --- Cross-concept false positive rate ---
    fp_rates: dict[str, float] = {}
    for concept in CONCEPTS:
        other = [c for c in CONCEPTS if c != concept][0]
        images_dir = data_root / concept / args.split / "images"
        fp_rates[concept] = cross_concept_fp_rate(
            model, processor, device,
            images_dir,
            PROMPT_BANK[other],
            thresholds[other],
        )

    # --- Scene robustness ---
    robustness = {c: scene_robustness(results_by_concept[c]) for c in CONCEPTS}

    print_consistency(results_by_concept, fp_rates, robustness)

    # --- Save ---
    def _agg(results: list[dict]) -> dict:
        return {
            "mean_iou": round(float(np.mean([r["canonical_iou"] for r in results])), 4),
            "mean_dice": round(float(np.mean([r["canonical_dice"] for r in results])), 4),
            "n_images": len(results),
            "per_prompt": {
                prompt: {
                    "mean_iou": round(float(np.mean([r["per_prompt"][prompt]["iou"] for r in results])), 4),
                    "mean_dice": round(float(np.mean([r["per_prompt"][prompt]["dice"] for r in results])), 4),
                }
                for prompt in (results[0]["per_prompt"] if results else {})
            },
            "pairwise_stability": round(
                float(np.mean([iou for r in results for iou in r["pairwise_ious"]])), 4
            ) if results else 0.0,
            "scene_robustness": robustness[concept],
        }

    eval_results = {
        "split": args.split,
        "thresholds": thresholds,
        "concepts": {concept: _agg(results_by_concept[concept]) for concept in CONCEPTS},
        "cross_concept_fp_rate": {c: round(v, 4) for c, v in fp_rates.items()},
    }

    out_path = Path("runs/eval_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(eval_results, f, indent=2)
    logger.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()
