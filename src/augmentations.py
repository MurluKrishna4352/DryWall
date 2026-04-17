"""
Albumentations augmentation pipelines for training and validation.

Spatial transforms are applied identically to image and mask.
Color transforms are applied to the image only (albumentations handles this).
"""

import cv2
import albumentations as A


def get_train_augmentations(config: dict) -> A.Compose:
    """
    Training augmentations applied jointly to image and mask.

    Args:
        config: full config dict; reads from config["augmentation"]

    Returns:
        albumentations Compose pipeline
    """
    aug_cfg = config["augmentation"]
    return A.Compose([
        A.HorizontalFlip(p=aug_cfg["horizontal_flip_prob"]),
        A.Rotate(
            limit=aug_cfg["rotation_limit"],
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            mask_value=0,
            p=0.5,
        ),
        A.ColorJitter(
            brightness=aug_cfg["brightness_limit"],
            contrast=aug_cfg["contrast_limit"],
            p=0.5,
        ),
    ])


def get_val_augmentations(config: dict) -> None:
    """No augmentation during validation or test."""
    return None
