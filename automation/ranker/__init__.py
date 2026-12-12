"""Variant ranker (deterministic, no LLM, no persistence). See rank.py.

Importing this package is cheap: cv2/easyocr load only when metrics_image runs.
"""

from automation.ranker.rank import (  # noqa: F401
    METHOD,
    RankerInputError,
    canonical_json,
    rank_file,
    rank_variants,
)
