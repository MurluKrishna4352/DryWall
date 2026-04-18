"""
Visualisation: triptych figures and training curves for the final report.

For each concept, selects the N best and N worst predictions by IoU and
generates a three-panel figure (original | GT overlay | prediction overlay).
Also produces a single summary grid combining examples from both concepts,
and a multi-seed training curve plot (train/val loss + val Dice vs epoch).

Output directory: report/figures/

Usage:
    python src/viz.py \
        --checkpoint runs/checkpoints/best \
        --config configs/config.yaml \
        --num_examples 4

    # Training curves only (no model needed):
    python src/viz.py \
        --checkpoint runs/checkpoints/run_seed42 \
        --config configs/config.yaml \
        --plot_curves
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm

from src.inference import load_model_and_processor, run_inference
from src.prompt_bank import CANONICAL_PROMPTS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_SEED_COLORS = {"42": "#1f77b4", "1337": "#ff7f0e", "2025": "#2ca02c"}


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(checkpoints_dir: Path, figures_dir: Path) -> None:
    """
    Read training_log.json from each seed subdirectory and plot:
      - top panel:    train loss + val loss vs epoch
      - bottom panel: val Dice vs epoch

    One line per seed, saved to figures_dir/training_curves.png.
    """
    seed_logs: dict[str, list[dict]] = {}
    for run_dir in sorted(checkpoints_dir.iterdir()):
        log_path = run_dir / "training_log.json"
        if not log_path.exists():
            continue
        seed = run_dir.name.replace("run_seed", "")
        with open(log_path) as f:
            seed_logs[seed] = json.load(f)

    if not seed_logs:
        logger.warning("No training_log.json files found under %s", checkpoints_dir)
        return

    fig, (ax_loss, ax_dice) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for seed, log in seed_logs.items():
        epochs = [e["epoch"] for e in log]
        color = _SEED_COLORS.get(seed, None)
        ax_loss.plot(epochs, [e["train_loss"] for e in log],
                     color=color, linestyle="--", alpha=0.7, label=f"seed {seed} train")
        ax_loss.plot(epochs, [e["val_loss"] for e in log],
                     color=color, linestyle="-", label=f"seed {seed} val")
        ax_dice.plot(epochs, [e["val_dice"] for e in log],
                     color=color, linestyle="-", label=f"seed {seed}")

    ax_loss.set_ylabel("Loss (BCE + Dice)")
    ax_loss.set_title("Training and Validation Loss")
    ax_loss.legend(fontsize=8)
    ax_loss.grid(alpha=0.3)

    ax_dice.set_xlabel("Epoch")
    ax_dice.set_ylabel("Val Dice")
    ax_dice.set_title("Validation Dice Score")
    ax_dice.legend(fontsize=8)
    ax_dice.grid(alpha=0.3)

    plt.tight_layout()
    out_path = figures_dir / "training_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved training curves: %s", out_path)


# ---------------------------------------------------------------------------
# Inference + ranking
# ---------------------------------------------------------------------------

def collect_ranked_results(
    model,
    processor,
    device: torch.device,
    images_dir: Path,
    masks_dir: Path,
    concept: str,
    threshold: float,
) -> list[dict]:
    """
    Run inference on all test images for one concept, compute IoU, return sorted list.

    Returns:
        list of dicts (sorted by iou ascending), each with keys:
        image_path, mask_path, iou, pred_mask_352 (bool ndarray)
    """
    image_paths = sorted(images_dir.glob("*"))
    mask_stems = {p.stem: p for p in masks_dir.glob("*.png")}
    prompt = CANONICAL_PROMPTS[concept]

    records: list[dict] = []
    for img_path in tqdm(image_paths, desc=f"Viz inference [{concept}]"):
        if img_path.stem not in mask_stems:
            continue

        image = Image.open(img_path).convert("RGB")
        mask_arr = np.array(Image.open(mask_stems[img_path.stem]).convert("L"))
        target = cv2.resize(
            (mask_arr > 127).astype(np.uint8), (352, 352), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

        prob = run_inference(model, processor, image, prompt, device)
        pred = prob >= threshold

        intersection = np.logical_and(pred, target).sum()
        union = np.logical_or(pred, target).sum()
        iou = 1.0 if union == 0 else float(intersection) / float(union)

        records.append({
            "image_path": img_path,
            "mask_path": mask_stems[img_path.stem],
            "iou": iou,
            "pred_mask_352": pred,
        })

    records.sort(key=lambda r: r["iou"])
    return records


# ---------------------------------------------------------------------------
# Triptych drawing
# ---------------------------------------------------------------------------

def _overlay(image_arr: np.ndarray, mask: np.ndarray, color: tuple, alpha: float) -> np.ndarray:
    """
    Blend a binary mask over an RGB image with a given colour and transparency.

    Args:
        image_arr: H×W×3 uint8 array
        mask: H×W bool array (True = foreground)
        color: (R, G, B) colour for the overlay
        alpha: blend factor for masked pixels

    Returns:
        H×W×3 uint8 blended array
    """
    out = image_arr.copy().astype(np.float32)
    color_layer = np.zeros_like(out)
    color_layer[mask] = color
    mask_3ch = np.stack([mask, mask, mask], axis=-1)
    out[mask_3ch] = (1 - alpha) * out[mask_3ch] + alpha * color_layer[mask_3ch]
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_triptych(
    ax_row: list,
    image_path: Path,
    mask_path: Path,
    pred_mask_352: np.ndarray,
    concept: str,
    iou: float,
    quality_label: str,
) -> None:
    """
    Fill one row of matplotlib axes with a triptych: original | GT | prediction.

    Args:
        ax_row: list of 3 matplotlib Axes
        image_path: source image
        mask_path: ground truth mask
        pred_mask_352: predicted binary mask at 352×352
        concept: "crack" or "taping"
        iou: IoU score for title
        quality_label: "Good prediction" or "Failure"
    """
    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size
    image_arr = np.array(image)

    # Ground truth mask at original resolution
    gt_arr = np.array(Image.open(mask_path).convert("L"))
    gt_mask = gt_arr > 127  # H×W bool

    # Prediction mask resized to original resolution
    pred_orig = cv2.resize(
        pred_mask_352.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)

    # Left: original
    ax_row[0].imshow(image_arr)
    ax_row[0].set_title("Original", fontsize=9)
    ax_row[0].axis("off")

    # Middle: GT overlay in green
    gt_overlay = _overlay(image_arr, gt_mask, color=(0, 200, 0), alpha=0.4)
    ax_row[1].imshow(gt_overlay)
    ax_row[1].set_title("Ground Truth", fontsize=9)
    ax_row[1].axis("off")

    # Right: prediction overlay in red
    pred_overlay = _overlay(image_arr, pred_orig, color=(220, 50, 50), alpha=0.4)
    ax_row[2].imshow(pred_overlay)
    ax_row[2].set_title("Prediction", fontsize=9)
    ax_row[2].axis("off")

    prompt = CANONICAL_PROMPTS[concept]
    ax_row[0].figure.suptitle(
        f"{concept} — prompt: '{prompt}' — IoU: {iou:.3f} — {quality_label}",
        fontsize=10, y=1.01,
    )


def save_triptych(
    image_path: Path,
    mask_path: Path,
    pred_mask_352: np.ndarray,
    concept: str,
    iou: float,
    quality_label: str,
    out_path: Path,
) -> None:
    """Save a single triptych figure to disk."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    draw_triptych(list(axes), image_path, mask_path, pred_mask_352, concept, iou, quality_label)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate visualisation figures for the report")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory with model.pt")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--threshold_crack", type=float, default=0.5)
    parser.add_argument("--threshold_taping", type=float, default=0.5)
    parser.add_argument("--num_examples", type=int, default=4,
                        help="Total examples per concept (half best, half worst)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--plot_curves", action="store_true",
                        help="Plot training curves from all seed logs and exit")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    figures_dir = Path(config["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_curves:
        checkpoints_dir = Path(args.checkpoint).parent
        plot_training_curves(checkpoints_dir, figures_dir)
        return

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Device: %s", device)

    thresholds = {"crack": args.threshold_crack, "taping": args.threshold_taping}

    model, processor = load_model_and_processor(Path(args.checkpoint), config, device)

    data_root = Path(config["data"]["train_dir"])

    n_per_quality = max(1, args.num_examples // 2)

    # Collect examples across concepts for the summary grid
    summary_examples: list[dict] = []  # 1 good + 1 bad per concept

    for concept in ("crack", "taping"):
        images_dir = data_root / concept / args.split / "images"
        masks_dir = data_root / concept / args.split / "masks"

        records = collect_ranked_results(
            model, processor, device, images_dir, masks_dir, concept, thresholds[concept]
        )
        if not records:
            logger.warning("No records for concept=%s", concept)
            continue

        # Best = highest IoU, worst = lowest IoU
        worst_records = records[:n_per_quality]
        best_records = records[-n_per_quality:]

        for idx, rec in enumerate(best_records, start=1):
            out_path = figures_dir / f"{concept}_good_{idx}.png"
            save_triptych(
                rec["image_path"], rec["mask_path"], rec["pred_mask_352"],
                concept, rec["iou"], "Good prediction", out_path,
            )

        for idx, rec in enumerate(worst_records, start=1):
            out_path = figures_dir / f"{concept}_bad_{idx}.png"
            save_triptych(
                rec["image_path"], rec["mask_path"], rec["pred_mask_352"],
                concept, rec["iou"], "Failure", out_path,
            )

        # Pick 1 best and 1 worst for the summary grid
        summary_examples.append({**best_records[-1], "concept": concept, "label": "Good"})
        summary_examples.append({**worst_records[0], "concept": concept, "label": "Failure"})

    # --- Summary grid ---
    if len(summary_examples) >= 4:
        # 4 rows (2 good, 2 bad interleaved by concept) × 3 columns
        n_rows = len(summary_examples)
        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows))
        if n_rows == 1:
            axes = [axes]  # ensure indexable

        for row_idx, ex in enumerate(summary_examples):
            row_axes = list(axes[row_idx])
            quality_label = ex["label"]
            draw_triptych(
                row_axes, ex["image_path"], ex["mask_path"],
                ex["pred_mask_352"], ex["concept"], ex["iou"], quality_label,
            )

        plt.tight_layout()
        grid_path = figures_dir / "summary_grid.png"
        fig.savefig(grid_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved summary grid: %s", grid_path)

    logger.info("All figures saved to %s", figures_dir)


if __name__ == "__main__":
    main()
