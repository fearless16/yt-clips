"""Variant ranker: score 2-3 cover or hook variants from cheap metrics and order them.

Stateless and deterministic. No LLM, no database, no learning: real outcomes are
learned only by ``shorts_intelligence``. The order DECIDES which variant is installed
(guardrails A5). Hard flags only demote (A1): a flagged variant is still ranked and
returned, it just sorts below every unflagged one.

    result = rank_variants([{"variant_id": "v01", "metrics": {...}, "hard": {"chat_free": True}}],
                           kind="cover")
    result["order"]   # ["v01", ...] ordered by (-score, variant_id)

Weights live in ``weights.json`` (versioned, every number labelled with its basis). They
change only through a new version that passes ``tools/rank_variants.py --eval``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

METHOD = "ranker-v1"
WEIGHTS_PATH = Path(__file__).with_name("weights.json")
DECIMALS = 6


class RankerInputError(ValueError):
    """A metric or input field is missing or invalid. ``field`` names it."""

    def __init__(self, field: str, message: str = "missing or invalid"):
        self.field = field
        super().__init__(f"{field}: {message}")


def load_weights(version: str | None = None, path: Path | None = None) -> tuple[str, dict]:
    """Return (version, spec) from weights.json. Unknown version raises RankerInputError."""
    path = Path(path or WEIGHTS_PATH)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RankerInputError("weights", f"cannot read {path}: {type(exc).__name__}: {exc}") from exc
    version = version or doc.get("default_version")
    spec = (doc.get("versions") or {}).get(version)
    if spec is None:
        raise RankerInputError("weights_version", f"unknown version {version!r}")
    return version, spec


def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def normalise(value: float, norm: dict) -> float:
    """Map a raw metric to 0..1 with the norm declared in weights.json."""
    kind = norm["kind"]
    if kind == "up":
        return _clip01((value - norm["lo"]) / (norm["hi"] - norm["lo"]))
    if kind == "down":
        return _clip01((norm["hi"] - value) / (norm["hi"] - norm["lo"]))
    if kind == "band":
        zero_lo, full_lo, full_hi, zero_hi = norm["band"]
        if full_lo <= value <= full_hi:
            return 1.0
        if value < full_lo:
            return _clip01((value - zero_lo) / (full_lo - zero_lo))
        return _clip01((zero_hi - value) / (zero_hi - full_hi))
    raise RankerInputError("weights", f"unknown norm kind {kind!r}")


def _number(variant_id: str, name: str, value) -> float:
    field = f"variants[{variant_id}].metrics.{name}"
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RankerInputError(field, f"need a finite number, got {value!r}")
    return float(value)


def round_floats(obj, places: int = DECIMALS):
    """Recursively round floats so the JSON is byte-stable."""
    if isinstance(obj, float):
        return round(obj, places) + 0.0  # + 0.0 turns -0.0 into 0.0
    if isinstance(obj, dict):
        return {k: round_floats(v, places) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, places) for v in obj]
    return obj


def canonical_json(obj) -> str:
    """Same input => identical bytes: sorted keys, floats rounded to 6 dp, LF newline."""
    return json.dumps(round_floats(obj), sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def rank_variants(variants: list[dict], *, kind: Literal["cover", "hook"],
                  weights_version: str = "w1", weights_path: Path | None = None) -> dict:
    """Score and order variants.

    variants: [{"variant_id": str, "metrics": {name: number}, "hard": {flag: True|False|None}}].
    Every metric weighted for ``kind`` must be present and finite (RankerInputError names it);
    other metrics are ignored. Hard flags: False demotes by the penalty in weights.json,
    True/None subtract nothing; a flag with no penalty entry raises. Order is (-score, variant_id).
    """
    version, spec = load_weights(weights_version, weights_path)
    kind_spec = spec.get(kind) if kind in ("cover", "hook") else None
    if kind_spec is None:
        raise RankerInputError("kind", f"expected 'cover' or 'hook', got {kind!r}")
    if not isinstance(variants, list) or not variants:
        raise RankerInputError("variants", "need a non-empty list")
    metric_specs, penalties = kind_spec["metrics"], kind_spec["hard_penalty"]
    total_weight = sum(m["weight"] for m in metric_specs.values())

    seen, scored = set(), []
    for index, variant in enumerate(variants):
        if not isinstance(variant, dict) or not isinstance(variant.get("variant_id"), str) \
                or not variant["variant_id"]:
            raise RankerInputError(f"variants[{index}].variant_id", "need a non-empty string")
        vid = variant["variant_id"]
        if vid in seen:
            raise RankerInputError(f"variants[{vid}].variant_id", "duplicate")
        seen.add(vid)
        metrics = variant.get("metrics")
        if not isinstance(metrics, dict):
            raise RankerInputError(f"variants[{vid}].metrics", "need an object")
        components, raw = {}, 0.0
        for name in sorted(metric_specs):
            if name not in metrics or metrics[name] is None:
                raise RankerInputError(f"variants[{vid}].metrics.{name}", "missing metric")
            components[name] = normalise(_number(vid, name, metrics[name]), metric_specs[name]["norm"])
            raw += metric_specs[name]["weight"] * components[name]
        raw /= total_weight
        failed = []
        for flag, state in sorted((variant.get("hard") or {}).items()):
            if flag not in penalties:
                raise RankerInputError(f"variants[{vid}].hard.{flag}", f"unknown hard flag for kind {kind!r}")
            if state is not None and not isinstance(state, bool):
                raise RankerInputError(f"variants[{vid}].hard.{flag}", f"need true, false or null, got {state!r}")
            if state is False:
                failed.append(flag)
        score = raw - sum(penalties[f] for f in failed)
        scored.append((round(score, DECIMALS), vid, raw, failed, components))

    scored.sort(key=lambda item: (-item[0], item[1]))
    result = {
        "kind": kind,
        "method": METHOD,
        "weights_version": version,
        "order": [item[1] for item in scored],
        "scores": {vid: score for score, vid, _raw, _f, _c in scored},
        "raw_scores": {vid: raw for _s, vid, raw, _f, _c in scored},
        "components": {vid: comps for _s, vid, _raw, _f, comps in scored},
        "demoted": {vid: failed for _s, vid, _raw, failed, _c in scored if failed},
    }
    return round_floats(result)


def rank_file(path: Path, *, weights_version: str = "w1") -> dict:
    """Rank the variants in a JSON file ``{"kind": ..., "variants": [...]}``."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RankerInputError("input", f"cannot read {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(doc, dict):
        raise RankerInputError("input", "top level must be an object")
    return rank_variants(doc.get("variants"), kind=doc.get("kind"),
                         weights_version=doc.get("weights_version") or weights_version)
