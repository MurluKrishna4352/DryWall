# PHASE 3: Dataset Class, Losses & Augmentations
# Paste this into Claude Code after Phase 2 is complete and data is verified

## Context Reminder

We have two datasets prepared in `data/processed/{cracks,taping}/{train,val,test}/{images,masks}/`. Each mask is a single-channel PNG with values {0, 255}. The prompt bank is defined in `src/prompt_bank.py`. Config is in `configs/config.yaml`.

Now we build the PyTorch data pipeline and loss function.

## What To Build In This Phase

Three files in `src/`:

### File 1: `src/augmentations.py`

Use `albumentations` library. Two functions:

```python
def get_train_augmentations(config: dict) -> A.Compose:
    """
    Training augmentations applied to BOTH image and mask simultaneously.
    
    Uses albumentations which handles image+mask jointly — spatial transforms
    (flip, rotate) are applied identically to both. Color transforms (brightness,
    contrast) are applied only to the image automatically.
    
    Read augmentation params from config["augmentation"].
    """
    # HorizontalFlip(p=config horizontal_flip_prob)
    # Rotate(limit=config rotation_limit, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0)
    # ColorJitter(brightness=config brightness_limit, contrast=config contrast_limit, p=0.5)
    #
    # DO NOT include: VerticalFlip, ElasticTransform, GaussianBlur, GridDistortion
    # Reason: VerticalFlip creates unrealistic orientations for wall images
    #         Elastic/Grid distortion destroys thin crack annotations
    #         Blur makes cracks harder to learn

def get_val_augmentations(config: dict) -> None:
    """No augmentation during validation/test. Returns None."""
    return None
```

**Important:** The albumentations Compose must use `additional_targets` or the standard `image` + `mask` pattern. When calling the transform, pass: `transformed = aug(image=image_np, mask=mask_np)`. The mask comes back as `transformed["mask"]`.

### File 2: `src/losses.py`

Two classes:

```python
class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    
    Dice = 2 * |pred ∩ truth| / (|pred| + |truth|)
    Loss = 1 - Dice
    
    Better than BCE alone for thin/sparse objects (cracks are ~3% of pixels).
    BCE alone lets the model cheat by predicting all-black and still getting 97% accuracy.
    Dice measures shape overlap directly, so all-black predictions get Dice = 0 → Loss = 1.
    
    Args:
        smooth: small constant added to numerator and denominator to avoid 0/0.
                Default 1.0 works well in practice.
    """
    def __init__(self, smooth: float = 1.0):
        ...
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: raw model output BEFORE sigmoid, shape (B, H, W) or (B, 1, H, W)
            targets: binary ground truth, shape (B, H, W), values 0.0 or 1.0
        Returns:
            Scalar loss value
        """
        # Step 1: Apply sigmoid to convert logits → probabilities (0 to 1)
        # Step 2: Flatten both predictions and targets to (B, H*W)
        # Step 3: Compute intersection = sum(pred * target) per sample
        # Step 4: Compute dice = (2 * intersection + smooth) / (sum(pred) + sum(target) + smooth)
        # Step 5: Return 1 - mean(dice)
        #
        # Handle shape: if logits is (B, 1, H, W), squeeze dim 1 first


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice loss for binary segmentation.
    
    BCE provides stable per-pixel gradients (good for optimization).
    Dice prevents the all-black prediction problem (good for segmentation quality).
    Together they complement each other.
    
    Loss = bce_weight * BCE(logits, targets) + dice_weight * Dice(logits, targets)
    
    Args:
        bce_weight: weight for BCE loss (default 0.5)
        dice_weight: weight for Dice loss (default 0.5)
    """
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        ...
        # self.bce = nn.BCEWithLogitsLoss()  ← operates on raw logits, applies sigmoid internally
        # self.dice = DiceLoss()
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: raw model output, shape (B, H, W) or (B, 1, H, W)
            targets: binary ground truth, shape (B, H, W), values 0.0 or 1.0
        Returns:
            Scalar combined loss
        """
        # Handle shape mismatch: squeeze logits if (B, 1, H, W) → (B, H, W)
        # Compute both losses
        # Return weighted sum
```

### File 3: `src/dataset.py` — PromptedSegDataset

This is the most critical file in the project. It connects images, masks, and text prompts into the format CLIPSeg expects.

```python
class PromptedSegDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for text-conditioned segmentation.
    
    Each sample is a (image, mask, text_prompt) triple.
    During training, prompts are randomly sampled from the prompt bank.
    During evaluation, the canonical prompt is used (or a specific one passed in).
    
    The CLIPSegProcessor handles:
    - Image: resize to 352×352, normalize to CLIP's expected range
    - Text: tokenize into input_ids and attention_mask
    
    We handle:
    - Loading image and mask from disk
    - Applying augmentations (training only)
    - Resizing the mask to 352×352 with NEAREST interpolation
    - Converting mask from {0, 255} uint8 → {0.0, 1.0} float32
    """
    
    def __init__(
        self,
        samples: list[tuple[Path, Path, str]],  # (image_path, mask_path, concept_key)
        processor,  # CLIPSegProcessor instance
        prompt_bank: dict[str, list[str]],
        augmentations=None,  # albumentations Compose or None
        split: str = "train",  # "train", "val", or "test"
    ):
        ...
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Returns:
            dict with keys:
                - pixel_values: torch.Tensor, shape (3, 352, 352) — preprocessed image
                - input_ids: torch.Tensor — tokenized text prompt
                - attention_mask: torch.Tensor — attention mask for text
                - labels: torch.Tensor, shape (352, 352) — binary mask as float
                - prompt: str — the text prompt used (for logging)
                - concept: str — "crack" or "taping" (for evaluation grouping)
                - image_id: str — filename stem for prediction file naming
        """
        image_path, mask_path, concept = self.samples[idx]
        
        # 1. Load image as RGB numpy array
        #    Use PIL: Image.open(path).convert("RGB") → np.array()
        
        # 2. Load mask as grayscale numpy array
        #    Use PIL: Image.open(path).convert("L") → np.array()
        #    Then threshold: mask = (mask_array > 127).astype(np.uint8) * 255
        #    This ensures clean binary values even if the PNG had compression artifacts
        
        # 3. Apply augmentations (training only)
        #    if self.augmentations is not None:
        #        transformed = self.augmentations(image=image, mask=mask)
        #        image, mask = transformed["image"], transformed["mask"]
        
        # 4. Select prompt
        #    Training: random.choice(self.prompt_bank[concept])
        #    Val/Test: canonical prompt (first in the list or from CANONICAL_PROMPTS)
        
        # 5. Process image + text through CLIPSegProcessor
        #    encoded = self.processor(
        #        text=prompt, images=Image.fromarray(image),
        #        padding="max_length", return_tensors="pt"
        #    )
        #    This gives us pixel_values (3, 352, 352), input_ids, attention_mask
        #    IMPORTANT: squeeze batch dimension — processor adds dim 0
        
        # 6. Resize mask to 352×352 using NEAREST interpolation
        #    mask_resized = cv2.resize(mask, (352, 352), interpolation=cv2.INTER_NEAREST)
        #    NEVER use bilinear for masks — it creates intermediate values
        
        # 7. Convert mask to float: mask_float = mask_resized.astype(np.float32) / 255.0
        #    Now values are 0.0 and 1.0
        
        # 8. Get image_id from filename stem (without extension)
        
        # 9. Return dict
    
    @classmethod
    def from_directory(
        cls,
        data_root: Path,  # e.g., Path("data/processed")
        concept: str,      # "crack" or "taping"
        split: str,        # "train", "val", or "test"
        processor,
        prompt_bank: dict,
        augmentations=None,
    ) -> "PromptedSegDataset":
        """
        Auto-discovers image/mask pairs from the folder structure.
        
        Expects:
            data_root/concept/split/images/  ← image files
            data_root/concept/split/masks/   ← mask files (same name, .png)
        
        Pairs them up by matching filename stems.
        Logs warning for any image without a corresponding mask (and skips it).
        """
        ...
    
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
        Builds a single dataset combining both concepts (crack + taping).
        Used for training — the model sees both concepts in each epoch.
        """
        # Get samples from both concepts
        # Combine into one list
        # Create single PromptedSegDataset with all samples
        ...
```

**Critical implementation details for dataset.py:**

1. **Error handling:** If an image or mask file is corrupted (PIL can't open it), log a warning with the filename and skip it. Don't crash the whole training run.

2. **PIL vs numpy dance:** CLIPSegProcessor expects a PIL Image as input (not numpy). So after augmentation (which works on numpy), convert back: `Image.fromarray(image_array)`.

3. **Squeeze batch dimension:** `self.processor(...)` returns tensors with a batch dimension (shape `(1, ...)`). Squeeze it: `encoded["pixel_values"] = encoded["pixel_values"].squeeze(0)`.

4. **Windows path compatibility:** Use `pathlib.Path` everywhere. Never use hardcoded `/` separators.

5. **Add a `__repr__` method** that prints: `PromptedSegDataset(split=train, concept=combined, n_samples=830)`.

## Testing This Phase

After building these files, I should be able to run this test:

```python
# Quick test to verify everything works
from pathlib import Path
from transformers import CLIPSegProcessor
from src.dataset import PromptedSegDataset
from src.prompt_bank import PROMPT_BANK
from src.losses import CombinedLoss
import torch

processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
dataset = PromptedSegDataset.build_combined_dataset(
    data_root=Path("data/processed"),
    split="train",
    processor=processor,
    prompt_bank=PROMPT_BANK,
)
print(f"Dataset: {dataset}")

sample = dataset[0]
print(f"pixel_values shape: {sample['pixel_values'].shape}")   # (3, 352, 352)
print(f"input_ids shape: {sample['input_ids'].shape}")          # (N,)
print(f"labels shape: {sample['labels'].shape}")                # (352, 352)
print(f"labels unique values: {torch.unique(sample['labels'])}") # tensor([0., 1.])
print(f"prompt: {sample['prompt']}")
print(f"concept: {sample['concept']}")

loss_fn = CombinedLoss(bce_weight=0.5, dice_weight=0.5)
fake_logits = torch.randn(4, 352, 352)
fake_targets = torch.randint(0, 2, (4, 352, 352)).float()
loss = loss_fn(fake_logits, fake_targets)
print(f"Loss: {loss.item():.4f}")  # Should be a finite number
```

Add this as a script `src/test_phase3.py` that I can run to verify everything works.

## Code Style

- Module docstrings on every file
- Function docstrings with Args/Returns
- Type hints on all function signatures
- Comments explaining WHY on non-obvious lines
- Use `logging` module
- Use `pathlib.Path`
