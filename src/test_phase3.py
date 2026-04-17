"""
Phase 3 smoke test — verifies dataset, dataloader, and loss function.

Run from the project root:
    python -m src.test_phase3
"""

from pathlib import Path

import torch
from transformers import CLIPSegProcessor

from src.dataset import PromptedSegDataset
from src.losses import CombinedLoss
from src.prompt_bank import PROMPT_BANK


def main() -> None:
    processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")

    dataset = PromptedSegDataset.build_combined_dataset(
        data_root=Path("data/processed"),
        split="train",
        processor=processor,
        prompt_bank=PROMPT_BANK,
    )
    print(f"Dataset: {dataset}")

    sample = dataset[0]
    print(f"pixel_values shape: {sample['pixel_values'].shape}")    # (3, 352, 352)
    print(f"input_ids shape:    {sample['input_ids'].shape}")        # (N,)
    print(f"labels shape:       {sample['labels'].shape}")           # (352, 352)
    print(f"labels unique:      {torch.unique(sample['labels'])}")   # tensor([0., 1.])
    print(f"prompt:             {sample['prompt']}")
    print(f"concept:            {sample['concept']}")

    loss_fn = CombinedLoss(bce_weight=0.5, dice_weight=0.5)
    fake_logits = torch.randn(4, 352, 352)
    fake_targets = torch.randint(0, 2, (4, 352, 352)).float()
    loss = loss_fn(fake_logits, fake_targets)
    print(f"Loss: {loss.item():.4f}")  # Should be a finite positive number


if __name__ == "__main__":
    main()
