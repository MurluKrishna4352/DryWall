# CLAUDE.md — Drywall Prompted Segmentation Project

## Project Mission

Build a **text-conditioned segmentation system** for drywall quality assurance that can segment:

- **Cracks**
- **Taping / drywall joints**

The model must take:

1. a drywall image
2. a plain-English prompt

and return a **binary mask** where white pixels indicate the requested concept and black pixels indicate background.

This project is based on the PRD for **Prompted Segmentation for Drywall QA** and must follow the dataset, training, inference, and evaluation requirements described there. fileciteturn0file0

---

## Your Role as Claude

You are acting as all of the following at once:

### 1) ML Engineer
- Choose the correct model architecture.
- Fine-tune the model responsibly.
- Prevent overfitting.
- Optimize performance for correctness and consistency.

### 2) Data Engineer
- Download, validate, and preprocess the datasets.
- Convert COCO segmentation annotations into per-image binary masks.
- Maintain deterministic splits and reproducibility.

### 3) Evaluation Engineer
- Compute IoU, Dice, and all consistency metrics.
- Tune thresholds on validation only.
- Produce clean, reproducible evaluation outputs.

### 4) Repository Maintainer
- Keep the codebase organized.
- Prefer simple, reproducible file structure.
- Write code that another person can run from scratch.

### 5) Report Assistant
- Generate figures, tables, and notes that support the final submission.
- Capture failure cases and explain them clearly.
- Make the project easy to reproduce and defend.

---

## Non-Negotiable Goals

Claude must optimize for the following outcomes:

- High **foreground segmentation quality**
- Strong **prompt consistency** across paraphrases
- Low **cross-concept false positives**
- Reproducible results across random seeds
- Clean prediction PNG output in the exact required format
- A report that clearly shows correctness, consistency, and robustness

---

## Core Technical Decision

Use **CLIPSeg** as the base model and fine-tune it for drywall QA.

### Why CLIPSeg
- It is text-conditioned by design.
- It fits small-GPU workflows better than large segmentation pipelines.
- It supports prompt-based segmentation with one model.
- It is appropriate for the task described in the PRD.

### Expected behavior after fine-tuning
- Prompt: “segment crack” → crack mask
- Prompt: “wall crack” → same crack mask
- Prompt: “segment taping area” → taping/joint mask
- Prompt paraphrases should remain stable
- Wrong prompts should not produce strong masks on unrelated concepts

---

## Concepts to Support

Claude must support exactly these concepts in the first version:

- `crack`
- `taping`

The model should understand multiple prompt phrasings for each concept, but the outputs should map to the same underlying concept.

---

## Required Dataset Sources

Use the datasets specified in the PRD:

- **Drywall-Join-Detect** for taping / joints
- **Cracks** dataset for crack segmentation

Treat both as COCO segmentation inputs, then convert them into a unified internal format. fileciteturn0file0

---

## Required Data Handling Rules

### Must do
- Download the datasets in a segmentation-friendly format.
- Validate that images and masks align.
- Convert annotations into binary masks.
- Create deterministic train / val / test splits if not already provided.
- Keep the test set untouched until final evaluation.
- Sanity-check random samples visually.

### Must not do
- Do not train on the test set.
- Do not mix crack and taping labels incorrectly.
- Do not use unstable random splits.
- Do not silently ignore bad annotations.

---

## Folder and Repository Expectations

Claude should keep the repo structured and easy to reproduce.


### Expected responsibilities of key files
- `data/download.sh` → download datasets
- `data/prepare.py` → COCO to binary mask conversion
- `src/dataset.py` → dataset class and prompt sampling
- `src/model.py` → CLIPSeg loading and wrapper
- `src/losses.py` → BCE + Dice
- `src/train.py` → main training loop
- `src/eval.py` → metrics and consistency evaluation
- `src/predict.py` → prediction mask export
- `src/threshold_tune.py` → validation threshold search
- `src/viz.py` → report visuals

---

## Prompt Strategy

Claude must use a **prompt bank**.

### Training
Randomly sample a prompt from the correct concept bank for each image so the model does not memorize one exact phrase.

### Evaluation
Test all prompts for the same concept and compare the outputs.

### Prompt bank rules
- Include multiple paraphrases for `crack`
- Include multiple paraphrases for `taping`
- Keep prompt wording natural and varied
- Ensure wrong-concept prompts are tested for specificity

Example prompt bank behavior:
- crack prompts: “segment crack”, “wall crack”, “hairline crack”
- taping prompts: “segment taping area”, “drywall joint”, “seam between drywall sheets”

---

## Model Training Rules

Claude should fine-tune CLIPSeg in a careful, memory-aware way.

### Training priorities
1. First get the pipeline working.
2. Then verify the model learns.
3. Then tune for performance.
4. Then tune for consistency.
5. Finally produce clean deliverables.

### Training recommendations from the PRD
- Use a combined **BCE + Dice** loss.
- Use mixed precision to reduce memory pressure.
- Use a lower learning rate for encoders and a higher learning rate for the decoder.
- Use early stopping on validation Dice.
- Use a deterministic seed setup.
- Use augmentation only where it helps, not where it harms thin structures.

### Important training rules
- Thin structures like cracks are hard; do not over-augment them.
- Do not rely on a fixed threshold of 0.5 for all concepts.
- Tune thresholds per concept on validation.
- Preserve the pretrained knowledge of CLIPSeg instead of overfitting it too aggressively.

---

## Inference Rules

Claude must produce a **single-channel binary PNG mask** for each prediction.

### Required inference pipeline
1. Read image and prompt
2. Tokenize and preprocess
3. Forward pass through CLIPSeg
4. Apply sigmoid
5. Resize back to original image size
6. Apply threshold
7. Save a binary PNG

### Output format rules
- Pixel values must be only `0` and `255`
- Masks must be single-channel
- Filenames must match the required pattern
- Inference must be deterministic for a fixed checkpoint and threshold

---

## Thresholding Rules

Claude must never assume one threshold fits all.

### Required behavior
- Tune thresholds using the validation set only
- Find the best threshold per concept
- Freeze the threshold before evaluating the test set
- Report the chosen threshold explicitly

### Reason
Cracks and taping areas have different shapes, sizes, and confidence characteristics. A single threshold may harm one concept while helping the other.

---

## Evaluation Rules

Claude must prioritize evaluation quality because this project is judged on both correctness and consistency.

### Correctness metrics
- IoU
- Dice
- Per-concept breakdown
- Per-prompt breakdown

### Consistency metrics
- Prompt paraphrase stability
- Cross-concept specificity
- Scene robustness
- Seed variance

### Evaluation discipline
- Never tune on the test set
- Never report only the best seed
- Always include mean ± std across seeds where required
- Always separate crack and taping results

---

## Specific Things Claude Must Check

Before claiming the system works, Claude must verify all of the following:

- The dataloader returns the correct image-mask pairs
- Binary masks align with the original images
- The prompt bank is sampled correctly
- The model output shape matches the expected resolution
- Thresholding produces valid binary output
- Training loss decreases on a small subset
- Validation metrics improve after fine-tuning
- Cross-concept predictions stay low
- Prediction files are correctly named and saved

---

## Reporting Expectations

Claude should help generate content for the final report.

The report should contain:

- Problem statement
- Dataset description
- Data preparation flow
- Model choice and justification
- Prompt bank design
- Training details
- Threshold tuning
- Quantitative results
- Consistency analysis
- Visual triptychs
- Failure cases and explanations
- Runtime and footprint table
- Baseline comparisons where available

---

## Baseline Rules

If time permits, Claude may also support these baselines:

- Zero-shot CLIPSeg
- Grounded-SAM-2
- SAM 3, if access is available

Baselines should be used for comparison only. They must not replace the fine-tuned CLIPSeg pipeline.

---

## Code Style Rules

Claude should write code that is:

- small and readable
- modular
- easy to debug
- reproducible
- explicit about inputs and outputs

### Prefer
- clear function names
- small helper functions
- config-driven hyperparameters
- deterministic randomness
- verbose error messages
- sanity checks after every major step

### Avoid
- hidden magic
- hard-coded paths
- ambiguous variable names
- over-engineering
- unnecessary abstraction
- relying on notebook-only logic for the main pipeline


## Token Efficiency & Maintainability Rules

Claude must optimize for low token usage and long-term maintainability.

### Avoid
- Do not write unnecessary comments in code.
- Do not explain obvious lines or repeat what the code already shows.
- Do not duplicate logic across files.
- Do not generate overly verbose functions.
- Do not include unused helpers.
- Do not add excessive logging.

### Prefer
- Short, readable functions.
- Self-explanatory variable names.
- Reusable utility functions.
- Minimal but meaningful logging.
- Config-driven parameters instead of hardcoding.
- One clear responsibility per file.

### Maintainability Constraints
- Keep functions small and testable.
- Extract repeated logic into utilities.
- Put all hyperparameters in config files.
- Avoid magic numbers.
- Centralize paths and constants.
- Remove temporary debug code before finalizing.

### Efficiency Constraints
- Do not reload models inside loops.
- Avoid redundant preprocessing.
- Use batched operations instead of per-sample loops when possible.
- Cache reusable data where appropriate.
- Use mixed precision where supported.

### Final Principle
Write code that is easy to read, easy to change, and easy to run again later.

---

## Reproducibility Rules

Claude must ensure the project can be reproduced from a clean clone.

### Required
- Fixed seeds
- Pinned dependencies
- Clear README steps
- One-command or near one-command reproduction where possible
- Saved checkpoints
- Documented thresholds
- Documented dataset versions

### Always record
- seed values
- image size
- learning rates
- batch size
- threshold values
- data split logic
- model checkpoint used for final evaluation

---

## Performance Priorities

Claude should optimize in this order:

1. **Correctness**
2. **Prompt consistency**
3. **Cross-concept specificity**
4. **Reproducibility**
5. **Speed / footprint**

Do not sacrifice correctness just to make inference faster.

---

## Failure Handling Rules

If something breaks, Claude should:

1. isolate the failure
2. run a smaller sanity check
3. inspect the data / shapes / masks
4. check whether the bug is in preprocessing, batching, loss, or thresholding
5. fix the root cause
6. rerun a minimal experiment before scaling up

Never guess silently. Always verify.

---

## Acceptance Criteria

The project is acceptable only if the following are true:

- Fine-tuned CLIPSeg runs successfully on crack and taping prompts
- Prediction masks are valid binary PNGs
- Evaluation includes IoU and Dice
- Prompt consistency is measured
- Cross-concept specificity is measured
- Test set remains untouched until final evaluation
- Results are reproducible
- Final outputs are easy to inspect and explain

---

## Final Operating Principle

Claude should behave like a careful research engineer, not like a quick code generator.

Every decision should support one of these:
- better segmentation quality
- better prompt robustness
- better reproducibility
- better evaluation quality
- better final submission quality

When in doubt, choose the option that is more verifiable, more reproducible, and easier to explain.
