# PHASE 4: Training Script
# Paste this into Claude Code after Phase 3 is complete and test_phase3.py passes

## Context Reminder

We have:
- `configs/config.yaml` — all hyperparameters
- `src/prompt_bank.py` — prompt bank with paraphrases
- `src/dataset.py` — PromptedSegDataset that loads (image, mask, prompt) triples
- `src/losses.py` — CombinedLoss (BCE + Dice)
- `src/augmentations.py` — training augmentations
- Data in `data/processed/{cracks,taping}/{train,val,test}/{images,masks}/`

Now we build the training loop — the heart of the project.

## What To Build In This Phase

### File: `src/train.py`

**Command line interface:**
```bash
# Quick test on tiny subset (LOCAL — 3050 Ti):
python src/train.py --config configs/config.yaml --seed 42 --subset 50

# Full training (COLAB):
python src/train.py --config configs/config.yaml --seed 42 --batch_size 16

# Override any config value via CLI:
python src/train.py --config configs/config.yaml --seed 42 --batch_size 2 --epochs 5
```

**Arguments:**
- `--config` (required): path to config YAML
- `--seed` (default: 42): random seed
- `--device` (default: auto-detect cuda/cpu): device to train on
- `--subset` (default: None): if set, use only this many images per concept (for quick local testing)
- `--batch_size` (default: None): override config batch size
- `--epochs` (default: None): override config epochs
- `--run_name` (default: auto from timestamp+seed): name for this run's checkpoint directory
- `--resume` (default: None): path to checkpoint to resume training from

**The training script must follow this exact structure. Add detailed comments at every step explaining WHAT is happening and WHY — I'm new to deep learning and need to learn from reading this code.**

### Section 1: Setup

```python
def setup_seed(seed: int):
    """
    Set ALL random seeds for full reproducibility.
    Without this, you get different results every run,
    making it impossible to debug or compare experiments.
    """
    # random.seed(seed)
    # np.random.seed(seed)
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)  — seeds ALL GPUs
    # torch.backends.cudnn.deterministic = True  — disables non-deterministic CUDA algorithms
    # torch.backends.cudnn.benchmark = False  — disables auto-tuner (which introduces randomness)
    # os.environ["PYTHONHASHSEED"] = str(seed)
```

### Section 2: Model Setup

```python
def setup_model(config: dict, device: torch.device):
    """
    Load pretrained CLIPSeg and set up differential learning rates.
    
    KEY CONCEPT: Differential learning rates.
    The CLIP encoders (image + text) were trained on 400M image-text pairs.
    They already know a LOT about the world. We want to adjust them gently (low LR).
    The decoder is small and needs to learn our specific task. We adjust it faster (high LR).
    
    This is like hiring an expert and giving them specific on-the-job training.
    You don't retrain their fundamental skills (low LR), just teach them your specific workflow (high LR).
    """
    # Load model and processor from HuggingFace
    # model = CLIPSegForImageSegmentation.from_pretrained(config["model"]["name"])
    # processor = CLIPSegProcessor.from_pretrained(config["model"]["name"])
    # model.to(device)
    
    # Separate parameters into two groups:
    # Group 1 — Decoder parameters: names containing "decoder" → high LR
    # Group 2 — Everything else (CLIP encoders) → low LR
    #
    # Use this pattern:
    # decoder_params = [p for n, p in model.named_parameters() if "decoder" in n]
    # encoder_params = [p for n, p in model.named_parameters() if "decoder" not in n]
    #
    # optimizer = AdamW([
    #     {"params": decoder_params, "lr": config lr_decoder},
    #     {"params": encoder_params, "lr": config lr_encoder},
    # ], weight_decay=config weight_decay)
    
    # Print parameter counts for each group (educational + useful for report)
    
    return model, processor, optimizer
```

### Section 3: Learning Rate Scheduler

```python
def setup_scheduler(optimizer, num_training_steps: int, warmup_fraction: float):
    """
    Linear warmup followed by cosine decay.
    
    WHY WARMUP: At the start of training, the model's weights are from pretraining —
    they're good but not tuned for our task. Large learning rates at the start can
    destroy these good weights (called "catastrophic forgetting"). Warmup starts with
    tiny LR and gradually increases, giving the model time to adjust gently.
    
    WHY COSINE DECAY: As training progresses, we want smaller and smaller updates
    because the model is getting closer to the optimal weights. Cosine decay smoothly
    reduces the LR to near-zero by the end.
    """
    # Use transformers.get_cosine_schedule_with_warmup
    # warmup_steps = int(num_training_steps * warmup_fraction)
```

### Section 4: Training Loop

```python
def train_one_epoch(
    model, train_loader, loss_fn, optimizer, scheduler, scaler, device,
    gradient_accumulation_steps: int, epoch: int
) -> float:
    """
    Train for one epoch. Returns average loss.
    
    KEY CONCEPTS explained in comments:
    - Gradient Accumulation: Our GPU can only fit batch_size=2, but we want
      the training dynamics of batch_size=16. Solution: run 8 forward passes,
      accumulate gradients, then do ONE update. The model "thinks" it saw 16 images.
    
    - Mixed Precision (bf16): Normal numbers use 32 bits. Half-precision uses 16 bits.
      This halves memory usage with minimal accuracy loss. The "scaler" handles
      the technical details of keeping training stable at lower precision.
    
    - autocast: A context manager that automatically converts operations to bf16
      where it's safe and keeps them at float32 where precision matters.
    """
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
        # Move data to GPU
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        # Forward pass with mixed precision
        # with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        #     outputs = model(
        #         pixel_values=pixel_values,
        #         input_ids=input_ids,
        #         attention_mask=attention_mask,
        #     )
        #     logits = outputs.logits  # Shape: (B, H, W) or (B, 1, H, W)
        #     # Squeeze if needed to match labels shape (B, H, W)
        #     loss = loss_fn(logits, labels)
        #     loss = loss / gradient_accumulation_steps  # Scale loss for accumulation
        
        # Backward pass with gradient scaling
        # scaler.scale(loss).backward()
        
        # Update weights every N accumulation steps
        # if (batch_idx + 1) % gradient_accumulation_steps == 0:
        #     scaler.step(optimizer)
        #     scaler.update()
        #     scheduler.step()
        #     optimizer.zero_grad()
        
        # Track loss (multiply back by accumulation steps to get true loss value)
        # total_loss += loss.item() * gradient_accumulation_steps
        
        # Print every 10 batches
        # if (batch_idx + 1) % 10 == 0:
        #     print(f"  Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item() * gradient_accumulation_steps:.4f}")
    
    return total_loss / len(train_loader)
```

### Section 5: Validation

```python
@torch.no_grad()
def validate(model, val_loader, loss_fn, device) -> dict:
    """
    Evaluate on validation set. Returns dict with loss, IoU, and Dice.
    
    @torch.no_grad() tells PyTorch not to track gradients during this function.
    This saves memory (no stored activations) and speeds up computation.
    We only need gradients during training (backward pass), not evaluation.
    """
    model.eval()  # Sets model to evaluation mode (disables dropout, uses running batch norm stats)
    
    total_loss = 0.0
    all_ious = []
    all_dices = []
    
    for batch in tqdm(val_loader, desc="Validating"):
        # Move to device, forward pass, compute loss
        # Convert logits to predictions: sigmoid → threshold at 0.5
        # Compute per-image IoU and Dice
        # Append to lists
    
    # IoU per image: intersection / union
    # Dice per image: 2 * intersection / (pred_area + truth_area)
    # Handle edge case: if both pred and truth are empty → IoU = 1.0, Dice = 1.0
    
    return {
        "val_loss": total_loss / len(val_loader),
        "val_iou": np.mean(all_ious),
        "val_dice": np.mean(all_dices),
    }
```

### Section 6: Checkpoint Management

```python
def save_checkpoint(model, optimizer, scheduler, epoch, val_dice, config, checkpoint_dir, run_name):
    """Save model checkpoint and training state."""
    # Save to: checkpoint_dir/run_name/
    # Contents:
    #   model.pt — model.state_dict() ONLY (not the full model — that's non-portable)
    #   training_state.pt — optimizer.state_dict(), scheduler.state_dict(), epoch, best_val_dice
    #   config.yaml — copy of the config used (for reproducibility)

def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """Load checkpoint for resuming training or inference."""
    # Load model.pt into model
    # Optionally load training_state.pt into optimizer and scheduler
    # Return the epoch and best_val_dice from the checkpoint
```

### Section 7: Main Function

```python
def main():
    """
    Main training entry point.
    
    Flow:
    1. Parse CLI args, load config
    2. Set seeds for reproducibility
    3. Setup model, optimizer, scheduler
    4. Create datasets and dataloaders
    5. Training loop with validation after each epoch
    6. Early stopping if val Dice doesn't improve
    7. Save best checkpoint
    """
    # Parse args
    # Load config, apply CLI overrides
    # Set seed
    # Print banner: GPU info, config summary, dataset sizes
    
    # Detect mixed precision support
    # Try bf16 first; if GPU doesn't support it, fall back to fp16
    # RTX 3050 Ti supports bf16, but add the fallback for safety
    
    # Create datasets
    # If --subset is set, log: "Using subset of {N} images per concept for quick testing"
    
    # Create DataLoaders
    # IMPORTANT on Windows: num_workers=0 is safest. Detect OS and set automatically.
    # pin_memory=True if using CUDA
    
    # Print: "Starting training: {epochs} epochs, batch_size={bs}, accumulation={acc}"
    # Print: "Effective batch size: {bs * acc}"
    # Print: "Total training steps: {len(train_loader) * epochs // acc}"
    
    # Training loop
    best_val_dice = 0.0
    patience_counter = 0
    training_log = []
    
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(...)
        val_metrics = validate(...)
        
        # Log this epoch
        training_log.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
        })
        
        # Print epoch summary
        print(f"Epoch {epoch}/{epochs} — Train Loss: {train_loss:.4f}, Val Loss: {val_metrics['val_loss']:.4f}, Val IoU: {val_metrics['val_iou']:.4f}, Val Dice: {val_metrics['val_dice']:.4f}")
        
        # Check for improvement
        if val_metrics["val_dice"] > best_val_dice:
            best_val_dice = val_metrics["val_dice"]
            patience_counter = 0
            save_checkpoint(...)  # Save best model
            print(f"  ★ New best Val Dice: {best_val_dice:.4f} — checkpoint saved")
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{early_stopping_patience}")
        
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    # Save training log
    # with open(checkpoint_dir / run_name / "training_log.json", "w") as f:
    #     json.dump(training_log, f, indent=2)
    
    # Print final summary
    total_time = time.time() - start_time
    print(f"\n{'='*50}")
    print(f"Training complete!")
    print(f"Best Val Dice: {best_val_dice:.4f}")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Checkpoint: {checkpoint_dir / run_name}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
```

## Critical Technical Details

1. **CLIPSeg logits shape:** `model(...).logits` may be `(B, H, W)` or `(B, 1, H, W)` depending on transformers version. Always handle both:
   ```python
   logits = outputs.logits
   if logits.dim() == 4:
       logits = logits.squeeze(1)  # (B, 1, H, W) → (B, H, W)
   ```

2. **Mixed precision on 3050 Ti:** bf16 is supported on Ampere (3050 Ti is Ampere). But add a fallback:
   ```python
   try:
       with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
           _ = torch.tensor([1.0], device=device, dtype=torch.bfloat16)
       amp_dtype = torch.bfloat16
   except:
       amp_dtype = torch.float16
   ```

3. **Windows num_workers:** Auto-detect:
   ```python
   import platform
   num_workers = 0 if platform.system() == "Windows" else config["data"]["num_workers"]
   ```

4. **Memory monitoring:** At the start, print:
   ```python
   if torch.cuda.is_available():
       gpu = torch.cuda.get_device_properties(0)
       print(f"GPU: {gpu.name}, VRAM: {gpu.total_mem / 1024**3:.1f} GB")
   ```

5. **Gradient accumulation edge case:** At the end of an epoch, there might be leftover accumulated gradients if `len(train_loader)` isn't divisible by `gradient_accumulation_steps`. Handle this by doing a final `scaler.step()` after the loop if needed.

6. **`if __name__ == "__main__":` is REQUIRED on Windows** for multiprocessing in DataLoader. Without it, Windows spawns child processes that re-execute the entire script.

## Code Style

- Detailed docstrings with educational explanations
- Comments explaining WHY at every non-obvious step
- Type hints on all functions
- Use `logging` module with level=INFO
- Use `argparse` for CLI
- Use `tqdm` for progress bars
- Use `pathlib.Path` for paths
