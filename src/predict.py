"""
Generate prediction masks for test images in the required submission format.

For each test image (both concepts), runs inference with BOTH canonical prompts
and saves single-channel binary PNGs to predictions/.

Filename format:  {image_id}__{prompt_slug}.png
    image_id   = source file stem (no extension)
    prompt_slug = prompt with spaces replaced by underscores
    separator  = double underscore __

Example output:  predictions/IMG_001__segment_crack.png

Usage:
    python src/predict.py \
        --checkpoint runs/checkpoints/best \
        --config configs/config.yaml \
        --split test \
        --threshold_crack 0.35 \
        --threshold_taping 0.50
"""
import argparse
import logging
import random
import sys
import time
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


def slug(prompt: str) -> str:
    """Convert prompt to filename-safe slug: spaces → underscores."""
    return prompt.replace(" ", "_")


def predict_image(
    model,
    processor,
    device: torch.device,
    image_path: Path,
    prompt: str,
    threshold: float,
    out_dir: Path,
) -> Path:
    """
    Run inference on one image+prompt, resize to original resolution, save PNG.

    Pixel values in output are strictly {0, 255}.

    Args:
        image_path: source image
        prompt: text prompt (determines filename slug and threshold)
        threshold: binarisation threshold
        out_dir: output directory

    Returns:
        Path to the saved PNG
    """
    original_image = Image.open(image_path).convert("RGB")
    original_w, original_h = original_image.size  # PIL returns (W, H)

    # Inference at 352×352
    prob_map = run_inference(model, processor, original_image, prompt, device)
    mask_352 = (prob_map >= threshold).astype(np.uint8)  # 0 or 1

    # Resize back to original resolution — NEAREST to keep hard edges
    mask_orig = cv2.resize(
        mask_352,
        (original_w, original_h),
        interpolation=cv2.INTER_NEAREST,
    )

    # Convert to {0, 255} uint8
    mask_out = (mask_orig * 255).astype(np.uint8)

    out_name = f"{image_path.stem}__{slug(prompt)}.png"
    out_path = out_dir / out_name
    Image.fromarray(mask_out, mode="L").save(out_path)
    return out_path


def verify_outputs(prediction_files: list[Path], n: int = 3) -> None:
    """Spot-check n random prediction files for correct format."""
    sample = random.sample(prediction_files, min(n, len(prediction_files)))
    print("\nVerification (random sample):")
    for path in sample:
        img = np.array(Image.open(path))
        assert img.ndim == 2, f"Not single-channel: {path}"
        assert set(np.unique(img)).issubset({0, 255}), f"Values not {{0,255}}: {path}"
        print(f"  OK {path.name}: shape={img.shape}, values={np.unique(img).tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate prediction masks for drywall segmentation")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory with model.pt")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--threshold_crack", type=float, default=0.5)
    parser.add_argument("--threshold_taping", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out_dir", default=None, help="Output directory (default: predictions/)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Device: %s | Split: %s", device, args.split)

    thresholds = {"crack": args.threshold_crack, "taping": args.threshold_taping}

    model, processor = load_model_and_processor(Path(args.checkpoint), config, device)

    data_root = Path(config["data"]["train_dir"])
    out_dir = Path(args.out_dir or config["paths"]["predictions_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", out_dir)

    # Both canonical prompts — applied to every image regardless of concept
    canonical_prompts = list(CANONICAL_PROMPTS.items())  # [(concept, prompt), ...]

    prediction_files: list[Path] = []
    n_images = 0
    total_time = 0.0

    for concept in ("crack", "taping"):
        images_dir = data_root / concept / args.split / "images"
        image_paths = sorted(images_dir.glob("*"))
        n_images += len(image_paths)

        for img_path in tqdm(image_paths, desc=f"Predict [{concept}]"):
            for prompt_concept, prompt in canonical_prompts:
                threshold = thresholds[prompt_concept]
                t0 = time.perf_counter()
                out_path = predict_image(
                    model, processor, device,
                    img_path, prompt, threshold, out_dir,
                )
                total_time += time.perf_counter() - t0
                prediction_files.append(out_path)

    avg_ms = (total_time / len(prediction_files) * 1000) if prediction_files else 0.0

    verify_outputs(prediction_files)

    print(f"\nPredictions saved to {out_dir}")
    print(f"Total images : {n_images}")
    print(f"Total masks  : {len(prediction_files)}")
    print(f"Avg inference: {avg_ms:.1f} ms/image")


if __name__ == "__main__":
    main()
