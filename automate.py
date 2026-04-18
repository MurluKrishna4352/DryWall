"""
Self-contained pipeline — trains all seeds, tunes thresholds, evaluates,
exports predictions, generates visualizations, and prints a final summary.

Run once from project root and leave it:
    python automate.py                          # all 3 seeds: 42, 1337, 2025
    python automate.py --seeds 42               # single seed
    python automate.py --seeds 1337 2025        # skip seed 42
    python automate.py --skip_train             # skip training, run rest (checkpoints must exist)
    python automate.py --seeds 42 --skip_train  # skip training for seed 42 only
"""

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Logging — console + timestamped file
# ---------------------------------------------------------------------------

LOG_DIR = Path("runs/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / f"automate_{ts}.log"),
    ],
)
logger = logging.getLogger(__name__)

CONFIG = "configs/config.yaml"
CKPT_DIR = Path("runs/checkpoints")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run(cmd: list[str], step: str) -> None:
    """Run a subprocess. Raises RuntimeError on non-zero exit."""
    logger.info("=== %s ===", step)
    logger.info("CMD: %s", " ".join(cmd))
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{step} failed (exit {result.returncode})")
    logger.info("=== %s DONE ===\n", step)


def get_thresholds(seed: int) -> tuple[float, float]:
    """Read per-concept thresholds tuned for this seed. Falls back to 0.5/0.5."""
    for path in (Path(f"runs/threshold_results_{seed}.json"), Path("runs/threshold_results.json")):
        if path.exists():
            try:
                data = json.loads(path.read_text())
                t_crack = data["crack"]["threshold"]
                t_taping = data["taping"]["threshold"]
                logger.info("Thresholds seed=%d — crack: %.2f  taping: %.2f", seed, t_crack, t_taping)
                return t_crack, t_taping
            except (KeyError, json.JSONDecodeError):
                pass
    logger.warning("Thresholds not found for seed %d — using 0.5 / 0.5", seed)
    return 0.5, 0.5


# ---------------------------------------------------------------------------
# Per-seed pipeline
# ---------------------------------------------------------------------------

def run_seed(seed: int, skip_train: bool) -> dict | None:
    """
    Full pipeline for one seed:
      train → threshold tune → eval → predict → viz

    Returns the eval results dict on success, None if a critical step fails.
    """
    run_name = f"run_seed{seed}"
    ckpt = CKPT_DIR / run_name

    logger.info("━" * 60)
    logger.info("SEED %d  run_name=%s", seed, run_name)
    logger.info("━" * 60)

    # ── Training ─────────────────────────────────────────────────────────────
    if not skip_train:
        try:
            run(
                [sys.executable, "src/train.py",
                 "--config", CONFIG, "--seed", str(seed), "--run_name", run_name],
                f"TRAINING seed={seed}",
            )
        except RuntimeError as exc:
            logger.error("Training failed for seed %d: %s", seed, exc)
            return None
    else:
        logger.info("Skipping training for seed %d (--skip_train)", seed)

    if not (ckpt / "model.pt").exists():
        logger.error("No model.pt at %s — cannot continue for seed %d", ckpt, seed)
        return None

    # ── Threshold Tuning ──────────────────────────────────────────────────────
    try:
        run(
            [sys.executable, "src/threshold_tune.py",
             "--checkpoint", str(ckpt), "--config", CONFIG],
            f"THRESHOLD TUNING seed={seed}",
        )
        generic = Path("runs/threshold_results.json")
        if generic.exists():
            Path(f"runs/threshold_results_{seed}.json").write_text(generic.read_text())
    except RuntimeError as exc:
        logger.warning("Threshold tuning failed for seed %d: %s — using 0.5/0.5", seed, exc)

    t_crack, t_taping = get_thresholds(seed)
    t_args = ["--threshold_crack", str(t_crack), "--threshold_taping", str(t_taping)]

    # ── Evaluation ────────────────────────────────────────────────────────────
    eval_file = Path(f"runs/eval_results_{seed}.json")
    try:
        run(
            [sys.executable, "src/eval.py",
             "--checkpoint", str(ckpt), "--config", CONFIG,
             "--split", "test", *t_args],
            f"EVALUATION seed={seed}",
        )
        generic_eval = Path("runs/eval_results.json")
        if generic_eval.exists():
            eval_file.write_text(generic_eval.read_text())
        eval_data = json.loads(eval_file.read_text())
    except Exception as exc:
        logger.error("Evaluation failed for seed %d: %s", seed, exc)
        return None

    # ── Prediction Export ─────────────────────────────────────────────────────
    try:
        run(
            [sys.executable, "src/predict.py",
             "--checkpoint", str(ckpt), "--config", CONFIG,
             "--split", "test", "--out_dir", f"predictions/seed{seed}", *t_args],
            f"PREDICTION EXPORT seed={seed}",
        )
    except RuntimeError as exc:
        logger.error("Prediction export failed for seed %d: %s", seed, exc)

    # ── Visualizations ────────────────────────────────────────────────────────
    try:
        run(
            [sys.executable, "src/viz.py",
             "--checkpoint", str(ckpt), "--config", CONFIG,
             "--split", "test", "--num_examples", "4", *t_args],
            f"VISUALIZATION seed={seed}",
        )
    except RuntimeError as exc:
        logger.error("Visualization failed for seed %d: %s", seed, exc)

    logger.info("Seed %d complete. Checkpoint: %s", seed, ckpt)
    return eval_data


# ---------------------------------------------------------------------------
# Cross-seed summary
# ---------------------------------------------------------------------------

def print_summary(results: dict[int, dict]) -> None:
    if not results:
        logger.warning("No results to summarize.")
        return

    logger.info("=" * 60)
    logger.info("FINAL CROSS-SEED SUMMARY  (%d seeds)", len(results))
    logger.info("=" * 60)

    concepts = ["crack", "taping"]
    for concept in concepts:
        ious  = [r["concepts"][concept]["mean_iou"]  for r in results.values() if concept in r.get("concepts", {})]
        dices = [r["concepts"][concept]["mean_dice"] for r in results.values() if concept in r.get("concepts", {})]
        if ious:
            logger.info("%-8s  IoU: %.3f ± %.3f  |  Dice: %.3f ± %.3f",
                        concept, np.mean(ious), np.std(ious), np.mean(dices), np.std(dices))

    all_ious  = [r["concepts"][c]["mean_iou"]  for r in results.values() for c in concepts if c in r.get("concepts", {})]
    all_dices = [r["concepts"][c]["mean_dice"] for r in results.values() for c in concepts if c in r.get("concepts", {})]
    if all_ious:
        logger.info("%-8s  IoU: %.3f ± %.3f  |  Dice: %.3f ± %.3f",
                    "OVERALL", np.mean(all_ious), np.std(all_ious), np.mean(all_dices), np.std(all_dices))

    summary = {
        str(seed): {
            concept: {
                "mean_iou":  data["concepts"][concept]["mean_iou"],
                "mean_dice": data["concepts"][concept]["mean_dice"],
            }
            for concept in concepts if concept in data.get("concepts", {})
        }
        for seed, data in results.items()
    }
    summary_path = Path("runs/summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Summary saved to %s", summary_path)
    logger.info("Log saved to %s", LOG_DIR / f"automate_{ts}.log")
    logger.info("All done.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Full drywall segmentation pipeline — all seeds")
    parser.add_argument("--seeds",      type=int, nargs="+", default=[42, 1337, 2025])
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training for all seeds (checkpoints must already exist)")
    args = parser.parse_args()

    logger.info("Pipeline started  seeds=%s  skip_train=%s", args.seeds, args.skip_train)

    all_results: dict[int, dict] = {}
    for seed in args.seeds:
        result = run_seed(seed, skip_train=args.skip_train)
        if result is not None:
            all_results[seed] = result
        else:
            logger.warning("Seed %d had critical errors — excluded from summary", seed)

    print_summary(all_results)


if __name__ == "__main__":
    main()
