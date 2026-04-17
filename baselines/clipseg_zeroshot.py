"""
Zero-shot CLIPSeg baseline — no fine-tuning, no checkpoint loading.

Runs pretrained CIDAS/clipseg-rd64-refined on the test set using canonical
prompts and computes IoU + Dice per concept. Results are saved to
runs/zeroshot_results.json.

Usage:
    python baselines/clipseg_zeroshot.py --config configs/config.yaml --split test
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
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

from src.eval import compute_dice, compute_iou
from src.prompt_bank import CANONICAL_PROMPTS, PROMPT_BANK

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CONCEPTS = ("crack", "taping")


@torch.no_grad()
def _infer(model, processor, image: Image.Image, prompt: str, device) -> np.ndarray:
    enc = processor(text=prompt, images=image, padding="max_length", return_tensors="pt")
    out = model(
        pixel_values=enc["pixel_values"].to(device),
        input_ids=enc["input_ids"].to(device),
        attention_mask=enc["attention_mask"].to(device),
    )
    logits = out.logits
    if logits.dim() == 4:
        logits = logits.squeeze(1)
    return torch.sigmoid(logits).squeeze(0).cpu().float().numpy()


def eval_concept_zeroshot(
    model, processor, device, images_dir: Path, masks_dir: Path, concept: str, threshold: float
) -> list[dict]:
    image_paths = sorted(images_dir.glob("*"))
    mask_stems = {p.stem: p for p in masks_dir.glob("*.png")}
    canonical = CANONICAL_PROMPTS[concept]
    results = []

    for img_path in tqdm(image_paths, desc=f"Zero-shot [{concept}]"):
        if img_path.stem not in mask_stems:
            logger.warning("No mask for %s — skipping", img_path.name)
            continue

        image = Image.open(img_path).convert("RGB")
        mask_arr = np.array(Image.open(mask_stems[img_path.stem]).convert("L"))
        target = cv2.resize(
            (mask_arr > 127).astype(np.uint8), (352, 352), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

        per_prompt = {}
        for prompt in PROMPT_BANK[concept]:
            prob = _infer(model, processor, image, prompt, device)
            binary = prob >= threshold
            per_prompt[prompt] = {
                "iou": round(compute_iou(binary, target), 4),
                "dice": round(compute_dice(binary, target), 4),
            }

        canon_mask = (_infer(model, processor, image, canonical, device) >= threshold)
        results.append({
            "image_id": img_path.stem,
            "canonical_iou": round(compute_iou(canon_mask, target), 4),
            "canonical_dice": round(compute_dice(canon_mask, target), 4),
            "per_prompt": per_prompt,
        })

    return results


def _print_table(results_by_concept: dict) -> None:
    cols = ["Concept", "IoU", "Dice", "N"]
    widths = [9, 7, 7, 5]

    def hline():
        return "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def row(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    print("\nZERO-SHOT CLIPSEG RESULTS")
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
    parser = argparse.ArgumentParser(description="Zero-shot CLIPSeg baseline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Device: %s | Split: %s | Threshold: %.2f", device, args.split, args.threshold)

    model_name = config["model"]["name"]
    logger.info("Loading pretrained %s (NO fine-tuning)", model_name)
    processor = CLIPSegProcessor.from_pretrained(model_name)
    model = CLIPSegForImageSegmentation.from_pretrained(model_name).to(device)
    model.eval()

    data_root = Path(config["data"]["train_dir"])
    results_by_concept: dict[str, list[dict]] = {}

    for concept in CONCEPTS:
        images_dir = data_root / concept / args.split / "images"
        masks_dir = data_root / concept / args.split / "masks"
        results_by_concept[concept] = eval_concept_zeroshot(
            model, processor, device, images_dir, masks_dir, concept, args.threshold
        )

    _print_table(results_by_concept)

    def _agg(results: list[dict]) -> dict:
        ious = [r["canonical_iou"] for r in results]
        dices = [r["canonical_dice"] for r in results]
        return {
            "mean_iou": round(float(np.mean(ious)), 4),
            "mean_dice": round(float(np.mean(dices)), 4),
            "n_images": len(results),
            "per_prompt": {
                prompt: {
                    "mean_iou": round(float(np.mean([r["per_prompt"][prompt]["iou"] for r in results])), 4),
                    "mean_dice": round(float(np.mean([r["per_prompt"][prompt]["dice"] for r in results])), 4),
                }
                for prompt in (results[0]["per_prompt"] if results else {})
            },
        }

    out = {
        "baseline": "zero_shot_clipseg",
        "model": model_name,
        "split": args.split,
        "threshold": args.threshold,
        "concepts": {c: _agg(results_by_concept[c]) for c in CONCEPTS},
    }

    out_path = Path("runs/zeroshot_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()
