"""
Interactive demo: segment a single image with a free-text prompt.

Usage:
    python src/demo.py \
        --image path/to/image.jpg \
        --prompt "segment crack" \
        --checkpoint runs/checkpoints/run_seed42 \
        --config configs/config.yaml \
        --threshold 0.4 \
        --out mask.png

The script saves a side-by-side figure (original | predicted mask overlay) and
the raw binary mask PNG. If --out is omitted, output goes to demo_output/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

from src.inference import load_model_and_processor, run_inference


def _overlay(image_arr: np.ndarray, mask: np.ndarray, color=(220, 50, 50), alpha=0.45):
    out = image_arr.copy().astype(np.float32)
    color_layer = np.zeros_like(out)
    color_layer[mask] = color
    m3 = np.stack([mask, mask, mask], axis=-1)
    out[m3] = (1 - alpha) * out[m3] + alpha * color_layer[m3]
    return np.clip(out, 0, 255).astype(np.uint8)


def run_demo(image_path: Path, prompt: str, checkpoint: Path, config: dict,
             threshold: float, out_path: Path, device: torch.device) -> None:
    image = Image.open(image_path).convert("RGB")
    image_arr = np.array(image)

    model, processor = load_model_and_processor(checkpoint, config, device)
    prob = run_inference(model, processor, image, prompt, device)

    import cv2
    pred_352 = prob >= threshold
    pred_orig = cv2.resize(
        pred_352.astype(np.uint8), (image.width, image.height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    # Save binary mask
    mask_img = Image.fromarray((pred_orig * 255).astype(np.uint8), mode="L")
    mask_out = out_path.parent / (out_path.stem + "_mask.png")
    mask_img.save(mask_out)
    print(f"Binary mask saved: {mask_out}")

    # Save side-by-side figure
    overlay = _overlay(image_arr, pred_orig)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.imshow(image_arr); ax1.axis("off"); ax1.set_title("Original")
    ax2.imshow(overlay);   ax2.axis("off"); ax2.set_title(f'Prediction — "{prompt}"')
    fig.suptitle(f"threshold={threshold}  |  foreground={pred_orig.mean()*100:.1f}%", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {out_path}")
    print(f"Foreground coverage: {pred_orig.mean()*100:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Drywall segmentation demo")
    parser.add_argument("--image",      required=True, help="Path to input image")
    parser.add_argument("--prompt",     required=True, help='Text prompt, e.g. "segment crack"')
    parser.add_argument("--checkpoint", default="runs/checkpoints/run_seed42",
                        help="Checkpoint directory (default: run_seed42)")
    parser.add_argument("--config",     default="configs/config.yaml")
    parser.add_argument("--threshold",  type=float, default=0.4,
                        help="Binarisation threshold (default 0.4)")
    parser.add_argument("--out",        default=None,
                        help="Output figure path (default: demo_output/<image_stem>_demo.png)")
    parser.add_argument("--device",     default=None)
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        sys.exit(f"Image not found: {image_path}")

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    if args.out:
        out_path = Path(args.out)
    else:
        out_dir = Path("demo_output")
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"{image_path.stem}_demo.png"

    run_demo(image_path, args.prompt, Path(args.checkpoint), config,
             args.threshold, out_path, device)


if __name__ == "__main__":
    main()
