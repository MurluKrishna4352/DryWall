"""
Loss functions for binary segmentation.

DiceLoss handles sparse foreground (cracks are ~3% of pixels) where BCE alone
lets the model cheat by predicting all-black.
CombinedLoss pairs BCE (stable gradients) with Dice (shape-overlap penalty).
"""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.

    Loss = 1 - (2 * |pred ∩ truth| + smooth) / (|pred| + |truth| + smooth)

    Args:
        smooth: epsilon to avoid 0/0 when both pred and target are empty.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: raw model output before sigmoid, shape (B, H, W) or (B, 1, H, W)
            targets: binary ground truth float, shape (B, H, W)

        Returns:
            Scalar Dice loss
        """
        if logits.dim() == 4:
            logits = logits.squeeze(1)

        preds = torch.sigmoid(logits)
        preds = preds.view(preds.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)

        intersection = (preds * targets_flat).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            preds.sum(dim=1) + targets_flat.sum(dim=1) + self.smooth
        )
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """
    BCE + Dice loss.

    BCE provides stable per-pixel gradients.
    Dice prevents the all-black prediction shortcut.

    Args:
        bce_weight: weight for BCE term (default 0.5)
        dice_weight: weight for Dice term (default 0.5)
    """

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: raw model output, shape (B, H, W) or (B, 1, H, W)
            targets: binary ground truth float, shape (B, H, W)

        Returns:
            Scalar combined loss
        """
        if logits.dim() == 4:
            logits = logits.squeeze(1)

        return self.bce_weight * self.bce(logits, targets) + \
               self.dice_weight * self.dice(logits, targets)
