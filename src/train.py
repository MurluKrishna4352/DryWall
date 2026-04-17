"""
Training script for text-conditioned drywall segmentation using CLIPSeg.

Run from project root:
    python src/train.py --config configs/config.yaml --seed 42 --subset 50
    python src/train.py --config configs/config.yaml --seed 42
"""

import argparse
import json
import logging
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path

# When invoked as `python src/train.py`, Python puts src/ on sys.path but not
# the project root. This line adds the root so `from src.X import Y` resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    CLIPSegForImageSegmentation,
    CLIPSegProcessor,
    get_cosine_schedule_with_warmup,
)

from src.augmentations import get_train_augmentations
from src.dataset import PromptedSegDataset
from src.losses import CombinedLoss
from src.prompt_bank import PROMPT_BANK

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Section 1: Reproducibility
# ---------------------------------------------------------------------------

def setup_seed(seed: int) -> None:
    """
    Set ALL random seeds for full reproducibility.

    Without this, PyTorch, NumPy, and Python's random module each maintain their
    own internal RNG state — producing different results on every run. We seed all
    of them identically so the same seed always reproduces the same training run.

    deterministic=True forces CUDA to use the deterministic version of each op
    (some kernels have multiple implementations; the non-deterministic ones are
    often faster but produce slightly different outputs each run).

    benchmark=False disables the CUDA auto-tuner, which picks the fastest conv
    algorithm at startup. The auto-tuner introduces randomness, so we turn it off.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)          # seeds ALL GPUs, not just GPU 0
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Section 2: Model Setup
# ---------------------------------------------------------------------------

def setup_model(config: dict, device: torch.device):
    """
    Load pretrained CLIPSeg and configure differential learning rates.

    KEY CONCEPT — Differential learning rates:
    CLIPSeg has two main parts:
      1. CLIP encoders (image + text): pre-trained on 400 M image-text pairs.
         They already understand vision and language. We nudge them gently with
         a LOW learning rate (lr_encoder) to preserve that knowledge.
      2. CLIPSeg decoder: a small network mapping encoder features to a
         segmentation mask. This is where task-specific learning happens.
         We use a HIGH learning rate (lr_decoder) so it adapts quickly.

    Think of it as hiring an expert: you don't retrain their general skills
    (low LR on the encoders), you just teach them your specific workflow
    (high LR on the decoder).
    """
    model_name = config["model"]["name"]
    model = CLIPSegForImageSegmentation.from_pretrained(model_name)
    processor = CLIPSegProcessor.from_pretrained(model_name)
    model.to(device)

    # Parameter names containing "decoder" belong to CLIPSeg's decoder head.
    # Everything else is part of the CLIP image/text encoders.
    decoder_params = [p for n, p in model.named_parameters() if "decoder" in n]
    encoder_params = [p for n, p in model.named_parameters() if "decoder" not in n]

    logger.info(
        "Decoder params: %s M | Encoder params: %s M",
        f"{sum(p.numel() for p in decoder_params) / 1e6:.1f}",
        f"{sum(p.numel() for p in encoder_params) / 1e6:.1f}",
    )

    optimizer = AdamW(
        [
            {"params": decoder_params, "lr": config["training"]["learning_rate_decoder"]},
            {"params": encoder_params, "lr": config["training"]["learning_rate_encoder"]},
        ],
        weight_decay=config["training"]["weight_decay"],
    )
    return model, processor, optimizer


# ---------------------------------------------------------------------------
# Section 3: LR Scheduler
# ---------------------------------------------------------------------------

def setup_scheduler(optimizer, num_training_steps: int, warmup_fraction: float):
    """
    Linear warmup followed by cosine decay.

    WHY WARMUP:
    At the start of training, the model's weights come from pretraining on a
    different task. A large LR early on can destroy those good weights
    (catastrophic forgetting). Warmup starts with a near-zero LR and ramps
    linearly up to the target LR over the first ~5 % of steps, giving the model
    time to adapt gently before receiving larger gradient updates.

    WHY COSINE DECAY:
    Later in training, the model is close to a good solution. We want smaller
    and smaller updates to avoid overshooting. Cosine decay smoothly reduces
    the LR from its peak to nearly zero by the final step.
    """
    warmup_steps = int(num_training_steps * warmup_fraction)
    return get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps,
    )


# ---------------------------------------------------------------------------
# Section 4: Training Loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model,
    train_loader: DataLoader,
    loss_fn: CombinedLoss,
    optimizer,
    scheduler,
    scaler,
    device: torch.device,
    gradient_accumulation_steps: int,
    epoch: int,
    amp_dtype,
) -> float:
    """
    Run one full pass over the training set. Returns the average loss.

    KEY CONCEPTS:

    Gradient Accumulation:
        A 4 GB GPU can only fit batch_size=2 at once, but very small batches
        produce noisy gradient estimates. Fix: run N forward passes without
        updating weights, accumulate the gradients, then do ONE weight update.
        With batch_size=2 and gradient_accumulation_steps=8, the model
        effectively trains with batch_size=16.

    Mixed Precision (bf16 / fp16):
        Normal PyTorch tensors are float32 (4 bytes). Half-precision uses 2 bytes,
        halving VRAM usage and speeding up matmul on modern GPUs. GradScaler
        handles fp16's underflow issue (gradients can become zero) by scaling the
        loss before backward. bf16 has a wider exponent range, so it doesn't
        need scaling — GradScaler is disabled for bf16.

    autocast:
        A context manager that automatically runs ops in reduced precision where
        safe and keeps them at float32 where precision matters (softmax, loss).
        You don't need to manually cast tensors.

    Gradient Clipping:
        Caps the gradient norm to 1.0. Prevents a single bad batch from causing
        a huge destructive weight update (exploding gradients).
    """
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()  # clear gradients at the start of each epoch

    for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} [train]")):
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # autocast selects lower precision for compatible ops automatically.
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits          # (B, H, W) or (B, 1, H, W)
            if logits.dim() == 4:
                logits = logits.squeeze(1)   # → (B, H, W)

            # Divide by accumulation steps so that after N gradient additions
            # the effective magnitude matches a single larger-batch gradient.
            loss = loss_fn(logits, labels) / gradient_accumulation_steps

        # scaler.scale() multiplies by the scale factor before backward.
        # For bf16/cpu (scaler disabled) this is a no-op.
        scaler.scale(loss).backward()

        is_last_batch = (batch_idx + 1) == len(train_loader)
        if (batch_idx + 1) % gradient_accumulation_steps == 0 or is_last_batch:
            # Unscale before clipping so clip_grad_norm sees true gradient magnitudes.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)   # skipped if gradients contain inf/nan
            scaler.update()          # adjust scale factor for next iteration
            scheduler.step()         # advance LR schedule
            optimizer.zero_grad()

        # Multiply back to log the true (unscaled) loss value.
        true_loss = loss.item() * gradient_accumulation_steps
        total_loss += true_loss

        if (batch_idx + 1) % 10 == 0:
            logger.info(
                "  Batch %d/%d — Loss: %.4f",
                batch_idx + 1, len(train_loader), true_loss,
            )

    return total_loss / len(train_loader)


# ---------------------------------------------------------------------------
# Section 5: Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(
    model,
    val_loader: DataLoader,
    loss_fn: CombinedLoss,
    device: torch.device,
    amp_dtype,
) -> dict:
    """
    Evaluate on the validation set. Returns loss, mean IoU, and mean Dice.

    @torch.no_grad() tells PyTorch to skip building the computation graph.
    During training, PyTorch stores all intermediate activations to enable the
    backward pass. During evaluation we don't need this, so skipping it saves
    memory and speeds up inference.

    model.eval() disables dropout and switches BatchNorm to use running
    statistics, ensuring deterministic outputs.

    Threshold 0.5 is used here for epoch-level monitoring only.
    The optimal threshold per concept will be tuned on val in Phase 5.
    """
    model.eval()
    total_loss = 0.0
    all_ious: list[float] = []
    all_dices: list[float] = []

    for batch in tqdm(val_loader, desc="Validating"):
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits
            if logits.dim() == 4:
                logits = logits.squeeze(1)
            loss = loss_fn(logits, labels)

        total_loss += loss.item()

        # sigmoid maps logits to [0, 1]; threshold at 0.5 for binary prediction.
        preds = (torch.sigmoid(logits) > 0.5).float()

        for pred, target in zip(preds, labels):
            pred_flat = pred.view(-1)
            target_flat = target.view(-1)

            intersection = (pred_flat * target_flat).sum().item()
            pred_area = pred_flat.sum().item()
            target_area = target_flat.sum().item()
            union = pred_area + target_area - intersection

            # Edge case: prediction and ground truth are both empty → perfect score.
            if union == 0:
                all_ious.append(1.0)
                all_dices.append(1.0)
            else:
                all_ious.append(intersection / union)
                denom = pred_area + target_area
                all_dices.append(2.0 * intersection / denom if denom > 0 else 1.0)

    return {
        "val_loss": total_loss / len(val_loader),
        "val_iou": float(np.mean(all_ious)),
        "val_dice": float(np.mean(all_dices)),
    }


# ---------------------------------------------------------------------------
# Section 6: Checkpoint Management
# ---------------------------------------------------------------------------

def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    best_val_dice: float,
    checkpoint_dir: Path,
    run_name: str,
) -> None:
    """
    Persist model weights and training state to disk.

    We save model.state_dict() (a plain dict of tensors) rather than the full
    model object because pickling the class definition breaks when you refactor
    code or upgrade libraries. state_dict() is portable across changes.

    Optimizer and scheduler state is saved separately so a run can be resumed
    exactly — including the current position in the LR schedule.
    """
    run_dir = checkpoint_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), run_dir / "model.pt")
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_val_dice": best_val_dice,
        },
        run_dir / "training_state.pt",
    )
    shutil.copy(args_config_path, run_dir / "config.yaml")  # snapshot for reproducibility


def load_checkpoint(
    checkpoint_path: Path, model, optimizer=None, scheduler=None
) -> tuple[int, float]:
    """Load weights and optionally restore training state for resuming."""
    model.load_state_dict(
        torch.load(checkpoint_path / "model.pt", map_location="cpu")
    )
    logger.info("Loaded model weights from %s", checkpoint_path / "model.pt")

    epoch, best_val_dice = 0, 0.0
    state_pt = checkpoint_path / "training_state.pt"
    if state_pt.exists() and (optimizer is not None or scheduler is not None):
        state = torch.load(state_pt, map_location="cpu")
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        epoch = state["epoch"]
        best_val_dice = state["best_val_dice"]
        logger.info("Resumed from epoch %d, best val Dice: %.4f", epoch, best_val_dice)

    return epoch, best_val_dice


# ---------------------------------------------------------------------------
# Section 7: Dataset Building
# ---------------------------------------------------------------------------

def build_datasets(config: dict, processor, subset: int | None):
    """
    Build train and val PromptedSegDatasets.

    When --subset N is given, only N images per concept are used — useful for
    verifying the full pipeline runs without waiting for a full training epoch.
    """
    data_root = Path(config["data"]["train_dir"])
    augmentations = get_train_augmentations(config)

    if subset is not None:
        logger.info("Using subset of %d images per concept for quick testing", subset)
        train_samples, val_samples = [], []
        for concept in ("crack", "taping"):
            tr = PromptedSegDataset.from_directory(
                data_root, concept, "train", processor, PROMPT_BANK, augmentations
            )
            vl = PromptedSegDataset.from_directory(
                data_root, concept, "val", processor, PROMPT_BANK
            )
            train_samples.extend(tr.samples[:subset])
            val_samples.extend(vl.samples[:subset])
        train_ds = PromptedSegDataset(train_samples, processor, PROMPT_BANK, augmentations, "train")
        val_ds = PromptedSegDataset(val_samples, processor, PROMPT_BANK, None, "val")
    else:
        train_ds = PromptedSegDataset.build_combined_dataset(
            data_root, "train", processor, PROMPT_BANK, augmentations
        )
        val_ds = PromptedSegDataset.build_combined_dataset(
            data_root, "val", processor, PROMPT_BANK
        )

    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Section 8: Main
# ---------------------------------------------------------------------------

# Module-level variable so save_checkpoint can access the config path string
# without threading it through every function signature.
args_config_path: str = "configs/config.yaml"


def main() -> None:
    """
    Main training entry point.

    Flow:
    1.  Parse CLI args, load config, apply overrides
    2.  Set seeds for reproducibility
    3.  Detect device and mixed-precision dtype
    4.  Load model, build optimizer and scheduler
    5.  Build datasets and DataLoaders
    6.  Training loop: train → validate → checkpoint → early-stop check
    7.  Save training log
    8.  Print final summary
    """
    global args_config_path

    parser = argparse.ArgumentParser(description="Train CLIPSeg for drywall segmentation")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    parser.add_argument("--subset", type=int, default=None, help="Images per concept (quick test)")
    parser.add_argument("--batch_size", type=int, default=None, help="Override config batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    parser.add_argument("--run_name", default=None, help="Checkpoint subdirectory name")
    parser.add_argument("--resume", default=None, help="Path to checkpoint dir to resume from")
    args = parser.parse_args()

    args_config_path = args.config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Allow CLI to override config values without editing the file.
    if args.batch_size is not None:
        config["training"]["batch_size_local"] = args.batch_size
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs

    setup_seed(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    logger.info("=" * 55)
    logger.info("Drywall Prompted Segmentation — Training")
    logger.info("Device : %s | Seed: %d", device, args.seed)
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        logger.info("GPU    : %s  (%.1f GB VRAM)", gpu.name, gpu.total_memory / 1024 ** 3)
    logger.info("=" * 55)

    # Mixed precision selection.
    # bf16 (bfloat16) has the same exponent range as float32 — gradients don't
    # underflow, so GradScaler isn't needed. fp16 is narrower; it needs scaling.
    # The RTX 3050 Ti (Ampere) supports bf16 natively; we probe and fall back.
    amp_dtype = torch.float32  # default (CPU training, or no mixed precision)
    use_scaler = False
    if device.type == "cuda":
        try:
            torch.tensor([1.0], device=device, dtype=torch.bfloat16)
            amp_dtype = torch.bfloat16
            logger.info("Mixed precision: bf16 (no gradient scaling needed)")
        except Exception:
            amp_dtype = torch.float16
            use_scaler = True
            logger.info("Mixed precision: fp16 (gradient scaling enabled)")

    # GradScaler is a no-op when enabled=False; this keeps the training loop
    # code identical for bf16, fp16, and CPU.
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_scaler)

    model, processor, optimizer = setup_model(config, device)
    loss_fn = CombinedLoss(
        bce_weight=config["loss"]["bce_weight"],
        dice_weight=config["loss"]["dice_weight"],
    )

    train_ds, val_ds = build_datasets(config, processor, args.subset)
    logger.info("Train: %s", train_ds)
    logger.info("Val  : %s", val_ds)

    # Windows DataLoader must use num_workers=0.
    # On Windows, multiprocessing uses the "spawn" start method, which re-imports
    # this entire script in each worker process. Without num_workers=0 (or the
    # `if __name__ == "__main__"` guard) this causes an infinite spawn loop.
    num_workers = 0 if platform.system() == "Windows" else config["data"]["num_workers"]
    batch_size = config["training"]["batch_size_local"]
    pin_memory = config["data"]["pin_memory"] and device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,  # avoid a tiny final batch skewing accumulation math
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    epochs = config["training"]["epochs"]
    grad_accum = config["training"]["gradient_accumulation_steps"]
    warmup_fraction = config["training"]["warmup_fraction"]
    early_stopping_patience = config["training"]["early_stopping_patience"]
    total_steps = len(train_loader) * epochs // grad_accum

    scheduler = setup_scheduler(optimizer, total_steps, warmup_fraction)

    run_name = args.run_name or f"run_seed{args.seed}_{int(time.time())}"
    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])

    start_epoch = 1
    best_val_dice = 0.0
    if args.resume:
        start_epoch, best_val_dice = load_checkpoint(
            Path(args.resume), model, optimizer, scheduler
        )
        start_epoch += 1

    logger.info(
        "Starting training: %d epochs | batch_size=%d | accumulation=%d",
        epochs, batch_size, grad_accum,
    )
    logger.info("Effective batch size : %d", batch_size * grad_accum)
    logger.info("Total training steps : %d", total_steps)

    patience_counter = 0
    training_log: list[dict] = []
    start_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, loss_fn, optimizer, scheduler,
            scaler, device, grad_accum, epoch, amp_dtype,
        )
        val_metrics = validate(model, val_loader, loss_fn, device, amp_dtype)

        training_log.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        logger.info(
            "Epoch %d/%d — Train Loss: %.4f | Val Loss: %.4f | Val IoU: %.4f | Val Dice: %.4f",
            epoch, epochs, train_loss,
            val_metrics["val_loss"], val_metrics["val_iou"], val_metrics["val_dice"],
        )

        if val_metrics["val_dice"] > best_val_dice:
            best_val_dice = val_metrics["val_dice"]
            patience_counter = 0
            save_checkpoint(
                model, optimizer, scheduler, epoch, best_val_dice,
                checkpoint_dir, run_name,
            )
            logger.info("  ★ New best Val Dice: %.4f — checkpoint saved", best_val_dice)
        else:
            patience_counter += 1
            logger.info(
                "  No improvement. Patience: %d/%d",
                patience_counter, early_stopping_patience,
            )

        if patience_counter >= early_stopping_patience:
            logger.info("Early stopping triggered at epoch %d", epoch)
            break

    # Persist epoch-by-epoch metrics for plotting in Phase 6.
    log_path = checkpoint_dir / run_name / "training_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(training_log, f, indent=2)

    total_time = time.time() - start_time
    logger.info("=" * 55)
    logger.info("Training complete!")
    logger.info("Best Val Dice : %.4f", best_val_dice)
    logger.info("Total time    : %.1f minutes", total_time / 60)
    logger.info("Checkpoint    : %s", checkpoint_dir / run_name)
    logger.info("=" * 55)


# REQUIRED on Windows: prevents multiprocessing from re-executing this script
# when spawning DataLoader worker processes.
if __name__ == "__main__":
    main()
