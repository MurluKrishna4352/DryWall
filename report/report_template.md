# Prompted Segmentation for Drywall QA — Technical Report

*Author: [Your Name]*  
*Date: [YYYY-MM-DD]*  
*Assignment: Origin Construction Robotics — Take-Home*

---

## 1. Goal Summary

<!-- 
Write 1 paragraph describing the task:
- What is being segmented (cracks, taping areas)?
- What is the input / output format?
- Why is text-conditioned segmentation useful here vs. a class-specific model?
-->

*[Placeholder — fill in after experiments are complete.]*

---

## 2. Approach

### Why CLIPSeg?

<!-- Explain: pre-trained vision-language alignment, lightweight decoder head,
     works well in low-data regimes, accepts arbitrary text prompts. -->

*[Placeholder]*

### Fine-Tuning Strategy

<!-- Describe:
  - Which layers are frozen vs. trained (encoder vs. decoder LR)
  - Mixed precision, gradient accumulation
  - Loss function: BCE + Dice, weights from config.yaml
-->

*[Placeholder]*

### Prompt Bank Strategy

<!-- Explain: multiple phrasings per concept, random sampling during training,
     full sweep during eval to measure consistency. -->

*[Placeholder]*

---

## 3. Data

| Concept | Roboflow Dataset | Train | Val | Test | Total |
|---------|-----------------|-------|-----|------|-------|
| Taping  | drywall-join-detect | — | — | — | — |
| Crack   | cracks-3ii36 | — | — | — | — |

<!-- Note any class imbalance, image resolution distribution, or annotation quirks. -->

*[Placeholder — populate after running prepare_data.py.]*

---

## 4. Training Details

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Model | CIDAS/clipseg-rd64-refined |
| Image size | 352 × 352 |
| Epochs | 40 |
| Batch size (local) | 2 |
| Batch size (Colab) | 16 |
| Gradient accumulation steps | 8 |
| Effective batch size | 16 |
| LR (decoder) | 1e-4 |
| LR (encoder) | 1e-5 |
| Weight decay | 0.01 |
| Warmup fraction | 5% |
| Early stopping patience | 7 |
| Mixed precision | fp16 |
| BCE weight | 0.5 |
| Dice weight | 0.5 |

### Augmentation

| Transform | Setting |
|-----------|---------|
| Horizontal flip | p = 0.5 |
| Rotation | ±10° |
| Brightness jitter | ±20% |
| Contrast jitter | ±20% |

---

## 5. Results: Correctness

*IoU and Dice score per concept, using the canonical prompt, averaged over 3 seeds.*

| Concept | Seed | IoU | Dice | Threshold |
|---------|------|-----|------|-----------|
| Crack   | 42   | —   | —    | —         |
| Crack   | 1337 | —   | —    | —         |
| Crack   | 2025 | —   | —    | —         |
| **Crack mean ± std** | | — | — | — |
| Taping  | 42   | —   | —    | —         |
| Taping  | 1337 | —   | —    | —         |
| Taping  | 2025 | —   | —    | —         |
| **Taping mean ± std** | | — | — | — |

---

## 6. Results: Consistency

### Paraphrase Stability

*IoU across all 8 prompts per concept (seed 42). Measures whether the model is
robust to rephrasing.*

| Prompt | Crack IoU | Taping IoU |
|--------|-----------|------------|
| "segment crack" / "segment taping area" | — | — |
| "segment wall crack" / "segment joint" | — | — |
| "segment the crack" / "segment tape" | — | — |
| "crack" / "segment drywall seam" | — | — |
| "wall crack" / "drywall joint" | — | — |
| "cracks on surface" / "taping area" | — | — |
| "fracture in drywall" / "seam between drywall sheets" | — | — |
| "hairline crack" / "joint compound area" | — | — |
| **Mean ± std** | — | — |

### Cross-Concept Specificity

*What IoU does the crack model score when given a taping prompt, and vice versa?
Lower is better — it means the model isn't hallucinating the wrong concept.*

| Model prompt | Target concept | IoU (should be low) |
|-------------|----------------|---------------------|
| "segment taping area" | crack images | — |
| "segment crack" | taping images | — |

---

## 7. Visual Examples

*8 triptych images: (input image | ground-truth mask | predicted mask)*

### Crack — Good Predictions

![Crack good example 1](figures/crack_good_1.png)
*Caption: [describe scene, IoU]*

![Crack good example 2](figures/crack_good_2.png)
*Caption: [describe scene, IoU]*

### Crack — Failure Cases

![Crack bad example 1](figures/crack_bad_1.png)
*Caption: [describe what went wrong]*

![Crack bad example 2](figures/crack_bad_2.png)
*Caption: [describe what went wrong]*

### Taping — Good Predictions

![Taping good example 1](figures/taping_good_1.png)
*Caption: [describe scene, IoU]*

![Taping good example 2](figures/taping_good_2.png)
*Caption: [describe scene, IoU]*

### Taping — Failure Cases

![Taping bad example 1](figures/taping_bad_1.png)
*Caption: [describe what went wrong]*

![Taping bad example 2](figures/taping_bad_2.png)
*Caption: [describe what went wrong]*

---

## 8. Baseline Comparisons

| Model | Crack IoU | Taping IoU | Notes |
|-------|-----------|------------|-------|
| CLIPSeg zero-shot (no fine-tuning) | — | — | Canonical prompt only |
| CLIPSeg fine-tuned (ours) | — | — | Best seed |
| Grounded-SAM-2 | — | — | [Phase 6] |
| SAM 3 | — | — | [Phase 6] |

---

## 9. Failure Analysis

*Patterns observed in low-IoU predictions:*

- [ ] *[Placeholder: e.g., thin hairline cracks missed entirely]*
- [ ] *[Placeholder: e.g., joints near image borders clipped]*
- [ ] *[Placeholder: e.g., over-segmentation on textured surfaces]*
- [ ] *[Placeholder: e.g., wrong concept activated by ambiguous prompts]*

---

## 10. Runtime & Footprint

| Metric | Value |
|--------|-------|
| Model parameters | — |
| Model size on disk | — |
| Training time (local, 40 epochs) | — |
| Training time (Colab T4, 40 epochs) | — |
| Inference time per image (GPU) | — |
| Inference time per image (CPU) | — |
| GPU used for final training | — |

---

## 11. Reproducibility

| Item | Detail |
|------|--------|
| Seeds | 42, 1337, 2025 |
| Python | 3.11 |
| PyTorch | — |
| Transformers | — |
| CUDA | 12.6 |
| GPU (local) | NVIDIA RTX 3050 Ti (4 GB) |
| GPU (Colab) | NVIDIA T4 (16 GB) |
| OS | Windows 11 / Ubuntu (Colab) |

To reproduce exactly, run:

```bash
bash setup_env.sh
python data/download_data.py
python data/prepare_data.py
python src/train.py --config configs/config.yaml --seed 42
python src/eval.py  --checkpoint runs/checkpoints/best/model.pt
```
