"""
Download raw datasets from Roboflow for the drywall segmentation pipeline.

Downloads two datasets in COCO Segmentation format:
  - Taping areas  → data/raw/taping/
  - Cracks        → data/raw/cracks/

How to get a free Roboflow API key:
  Sign up at https://app.roboflow.com → Settings → Roboflow API → Copy your Private API Key
"""

# ---------------------------------------------------------------------------
# Imports — stdlib
# ---------------------------------------------------------------------------
import argparse
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Imports — third-party
# ---------------------------------------------------------------------------
from roboflow import Roboflow

# ---------------------------------------------------------------------------
# Logging setup — all messages go through the logger, never bare print()
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset registry
# Parsed from the Roboflow Universe URLs:
#   https://universe.roboflow.com/<workspace>/<project>
#
# If a download fails with "project not found", double-check the workspace
# slug and project slug here — they must match the URL exactly.
# Version numbers can be found on the dataset's Roboflow Universe page
# (click "Download" to see available versions).
# ---------------------------------------------------------------------------
DATASETS: dict[str, dict] = {
    "taping": {
        "workspace": "objectdetect-pu6rn",
        "project":   "drywall-join-detect",
        "version":   4,          # ← update if a newer version is published
        "output_dir": "data/raw/taping",
    },
    "crack": {
        "workspace": "fyp-ny1jt",
        "project":   "cracks-3ii36",
        "version":   3,          # ← update if a newer version is published
        "output_dir": "data/raw/cracks",
    },
}

# Download format — COCO JSON with polygon segmentation annotations
ROBOFLOW_FORMAT = "coco-segmentation"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_images_in_dir(directory: Path) -> int:
    """Return the number of image files (.jpg, .jpeg, .png) in *directory*."""
    return sum(
        1 for f in directory.rglob("*")
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"} and f.is_file()
    )


def _already_downloaded(output_dir: Path) -> bool:
    """
    Return True if the dataset looks like it has already been downloaded.

    We consider the download complete if the directory exists AND contains
    at least one COCO JSON annotation file.
    """
    if not output_dir.exists():
        return False
    json_files = list(output_dir.rglob("_annotations.coco.json"))
    return len(json_files) > 0


def _print_dataset_summary(concept: str, output_dir: Path) -> None:
    """
    Print a quick summary showing how many images were downloaded per split.

    Roboflow creates sub-folders named 'train', 'valid', and optionally 'test'.
    """
    log.info("  %-8s summary:", concept)
    for split_dir in sorted(output_dir.iterdir()):
        if not split_dir.is_dir():
            continue
        n = _count_images_in_dir(split_dir)
        log.info("    %-8s → %d images", split_dir.name, n)


# ---------------------------------------------------------------------------
# Core download logic
# ---------------------------------------------------------------------------

def download_dataset(
    rf: Roboflow,
    concept: str,
    info: dict,
    root: Path,
) -> None:
    """
    Download a single Roboflow dataset in COCO-segmentation format.

    Args:
        rf:      Authenticated Roboflow client.
        concept: Human-readable name, e.g. "taping" or "crack".
        info:    Entry from DATASETS dict (workspace, project, version, output_dir).
        root:    Project root — output_dir is resolved relative to this.
    """
    output_dir = root / info["output_dir"]

    # ---- Skip if already present ----------------------------------------
    if _already_downloaded(output_dir):
        log.info("[%s] Already downloaded at %s — skipping.", concept, output_dir)
        _print_dataset_summary(concept, output_dir)
        return

    log.info("[%s] Starting download (workspace=%s, project=%s, version=%d)…",
             concept, info["workspace"], info["project"], info["version"])

    # ---- Download via Roboflow Python API --------------------------------
    try:
        project = rf.workspace(info["workspace"]).project(info["project"])
        version = project.version(info["version"])

        # Roboflow's download() creates the output directory automatically.
        # The 'location' parameter sets the root folder for the dataset.
        version.download(
            model_format=ROBOFLOW_FORMAT,
            location=str(output_dir),
            overwrite=False,
        )
        log.info("[%s] Download complete → %s", concept, output_dir)

    except Exception as exc:
        log.error(
            "[%s] Download failed: %s\n"
            "  Check your API key, internet connection, and the workspace/project/version "
            "values in DATASETS at the top of this file.",
            concept, exc,
        )
        sys.exit(1)

    # ---- Print per-split image counts ------------------------------------
    _print_dataset_summary(concept, output_dir)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Roboflow datasets for the drywall segmentation pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python data/download_data.py --api_key YOUR_API_KEY\n\n"
            "Get a free API key: https://app.roboflow.com → Settings → Roboflow API"
        ),
    )
    parser.add_argument(
        "--api_key",
        type=str,
        required=True,
        help="Your private Roboflow API key (never hardcode this).",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Project root directory (default: current working directory).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()

    log.info("Project root: %s", root)
    log.info("Download format: %s", ROBOFLOW_FORMAT)

    # Authenticate once; reuse for both datasets
    rf = Roboflow(api_key=args.api_key)

    for concept, info in DATASETS.items():
        download_dataset(rf, concept, info, root)

    log.info("All datasets ready. Run 'python data/prepare_data.py' next.")


if __name__ == "__main__":
    main()
