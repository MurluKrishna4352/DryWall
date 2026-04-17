"""
Prompt bank for text-conditioned segmentation.

Each concept has multiple phrasings. During training, we randomly sample one
per image to prevent the model from memorizing a single exact string.
During evaluation, we test ALL phrasings to measure consistency.
"""

# ---------------------------------------------------------------------------
# Prompt bank — add / remove phrasings here, not inside training code
# ---------------------------------------------------------------------------

PROMPT_BANK: dict[str, list[str]] = {
    "crack": [
        "segment crack",
        "segment wall crack",
        "segment the crack",
        "crack",
        "wall crack",
        "cracks on surface",
        "fracture in drywall",
        "hairline crack",
    ],
    "taping": [
        "segment taping area",
        "segment joint",
        "segment tape",
        "segment drywall seam",
        "drywall joint",
        "taping area",
        "seam between drywall sheets",
        "joint compound area",
    ],
}

# The default (canonical) prompt for each concept.
# Used during evaluation unless a specific prompt is passed via --prompt.
CANONICAL_PROMPTS: dict[str, str] = {
    "crack": "segment crack",
    "taping": "segment taping area",
}
