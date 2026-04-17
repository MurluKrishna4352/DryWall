"""
Shared inference utilities used by threshold_tune, eval, predict, and viz.

Centralises model loading and single-image forward pass so the four downstream
scripts never duplicate CLIPSeg boilerplate.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from PIL import Image
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor


def load_model_and_processor(
    checkpoint_path: Path, config: dict, device: torch.device
) -> tuple:
    """
    Load CLIPSeg from a checkpoint directory.

    Args:
        checkpoint_path: directory containing model.pt
        config: config dict (must have model.name)
        device: target device

    Returns:
        (model, processor) — model is in eval mode on device
    """
    model = CLIPSegForImageSegmentation.from_pretrained(config["model"]["name"])
    state_dict = torch.load(
        checkpoint_path / "model.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    processor = CLIPSegProcessor.from_pretrained(config["model"]["name"])
    return model, processor


@torch.no_grad()
def run_inference(
    model,
    processor,
    image: Image.Image,
    prompt: str,
    device: torch.device,
) -> np.ndarray:
    """
    Single-image inference with CLIPSeg.

    Args:
        model: CLIPSegForImageSegmentation in eval mode
        processor: CLIPSegProcessor
        image: PIL RGB image
        prompt: text prompt
        device: torch device

    Returns:
        Probability map, shape (352, 352), float32, values in [0, 1]
    """
    encoded = processor(
        text=prompt,
        images=image,
        padding="max_length",
        return_tensors="pt",
    )
    outputs = model(
        pixel_values=encoded["pixel_values"].to(device),
        input_ids=encoded["input_ids"].to(device),
        attention_mask=encoded["attention_mask"].to(device),
    )
    logits = outputs.logits
    if logits.dim() == 4:
        logits = logits.squeeze(1)
    return torch.sigmoid(logits).squeeze(0).cpu().float().numpy()
