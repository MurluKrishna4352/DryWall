"""
PyTorch Dataset for text-conditioned drywall segmentation.

Each sample is a (image, mask, prompt) triple fed to CLIPSeg.
Supports per-concept or combined loading, with optional albumentations.
"""

import logging
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.prompt_bank import CANONICAL_PROMPTS

logger = logging.getLogger(__name__)


class PromptedSegDataset(torch.utils.data.Dataset):
    """
    Dataset pairing images, binary masks, and text prompts for CLIPSeg.

    Args:
        samples: list of (image_path, mask_path, concept_key) triples
        processor: CLIPSegProcessor instance
        prompt_bank: dict mapping concept -> list of prompt strings
        augmentations: albumentations Compose or None
        split: "train", "val", or "test"
    """

    def __init__(
        self,
        samples: list[tuple[Path, Path, str]],
        processor,
        prompt_bank: dict[str, list[str]],
        augmentations=None,
        split: str = "train",
    ):
        self.samples = samples
        self.processor = processor
        self.prompt_bank = prompt_bank
        self.augmentations = augmentations
        self.split = split

        # Infer concept label for __repr__
        concepts = {c for _, _, c in samples}
        self._concept_label = next(iter(concepts)) if len(concepts) == 1 else "combined"

    def __len__(self) -> int:
        return len(self.samples)

    def __repr__(self) -> str:
        return (
            f"PromptedSegDataset(split={self.split}, "
            f"concept={self._concept_label}, "
            f"n_samples={len(self.samples)})"
        )

    def __getitem__(self, idx: int) -> dict:
        """
        Returns:
            dict with keys: pixel_values, input_ids, attention_mask,
                            labels, prompt, concept, image_id
        """
        image_path, mask_path, concept = self.samples[idx]

        # --- load image ---
        try:
            image = np.array(Image.open(image_path).convert("RGB"))
        except Exception as exc:
            logger.warning("Skipping corrupt image %s: %s", image_path, exc)
            return self.__getitem__((idx + 1) % len(self.samples))

        # --- load mask and ensure clean binary values ---
        try:
            mask_arr = np.array(Image.open(mask_path).convert("L"))
        except Exception as exc:
            logger.warning("Skipping corrupt mask %s: %s", mask_path, exc)
            return self.__getitem__((idx + 1) % len(self.samples))

        mask = (mask_arr > 127).astype(np.uint8) * 255

        # --- augment (training only) ---
        if self.augmentations is not None:
            transformed = self.augmentations(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]

        # --- select prompt ---
        if self.split == "train":
            prompt = random.choice(self.prompt_bank[concept])
        else:
            prompt = CANONICAL_PROMPTS[concept]

        # --- process through CLIPSegProcessor ---
        encoded = self.processor(
            text=prompt,
            images=Image.fromarray(image),
            padding="max_length",
            return_tensors="pt",
        )
        # Processor adds a batch dim — remove it
        pixel_values = encoded["pixel_values"].squeeze(0)
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)

        # --- resize mask to model resolution with NEAREST (no blending) ---
        mask_resized = cv2.resize(mask, (352, 352), interpolation=cv2.INTER_NEAREST)
        labels = torch.from_numpy(mask_resized.astype(np.float32) / 255.0)

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt": prompt,
            "concept": concept,
            "image_id": image_path.stem,
        }

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_directory(
        cls,
        data_root: Path,
        concept: str,
        split: str,
        processor,
        prompt_bank: dict,
        augmentations=None,
    ) -> "PromptedSegDataset":
        """
        Auto-discover image/mask pairs under data_root/concept/split/.

        Args:
            data_root: root of processed data (e.g. Path("data/processed"))
            concept: "crack" or "taping"
            split: "train", "val", or "test"
            processor: CLIPSegProcessor
            prompt_bank: dict mapping concept -> prompts
            augmentations: albumentations Compose or None

        Returns:
            PromptedSegDataset for the requested concept/split
        """
        images_dir = data_root / concept / split / "images"
        masks_dir = data_root / concept / split / "masks"

        image_paths = sorted(images_dir.glob("*"))
        mask_stems = {p.stem: p for p in masks_dir.glob("*.png")}

        samples = []
        for img_path in image_paths:
            if img_path.stem not in mask_stems:
                logger.warning("No mask for image %s — skipping", img_path.name)
                continue
            samples.append((img_path, mask_stems[img_path.stem], concept))

        logger.info("Loaded %d samples for concept=%s split=%s", len(samples), concept, split)
        return cls(samples, processor, prompt_bank, augmentations, split)

    @classmethod
    def build_combined_dataset(
        cls,
        data_root: Path,
        split: str,
        processor,
        prompt_bank: dict,
        augmentations=None,
    ) -> "PromptedSegDataset":
        """
        Build a single dataset with both crack and taping samples.

        Args:
            data_root: root of processed data
            split: "train", "val", or "test"
            processor: CLIPSegProcessor
            prompt_bank: dict mapping concept -> prompts
            augmentations: albumentations Compose or None

        Returns:
            PromptedSegDataset with all samples from both concepts
        """
        all_samples = []
        for concept in ("crack", "taping"):
            ds = cls.from_directory(data_root, concept, split, processor, prompt_bank, augmentations)
            all_samples.extend(ds.samples)

        logger.info("Combined dataset: %d total samples for split=%s", len(all_samples), split)
        return cls(all_samples, processor, prompt_bank, augmentations, split)
