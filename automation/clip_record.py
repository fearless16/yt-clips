"""Where one Short stands, read from today's sidecars. Phase 0 of docs/PLAN-2026-12-17-clip-record.md.

Read-only: `ClipRecord.load` and the CLI never write. `status` is the last step met in a row:
rendered -> finished -> qc_pass -> seo_ok -> covered -> approved -> delivered.
Where the next step failed on purpose it says so instead: qc_fail, seo_failed, rejected.
`stale` lists the sections whose input changed after they were written ("qc", "review").

    python -m automation.clip_record shorts/            one line per clip
    python -m automation.clip_record shorts/ --compare  also run release_review.release_status; "!!" = they disagree
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from automation.artifacts import read_metadata, sha256
from automation.release_review import SCHEMA_VERSION, _review_digest, release_status

STEPS = ("rendered", "finished", "qc_pass", "seo_ok", "covered", "approved", "delivered")


def _json(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _side(clip: Path, suffix: str) -> Path:
    return clip.with_name(f"{clip.stem}{suffix}")


def _review_changed(review: dict) -> bool:
    """True when a file the review was built from no longer has the recorded hash. The source stream
    is hashed by release_review (cached per path, size and mtime); a deleted stream counts as changed."""
    from automation.release_review import _source_sha256
    for name, entry in (review.get("artifacts") or {}).items():
        if not isinstance(entry, dict):
            continue
        path = Path(str(entry.get("path") or ""))
        if not path.is_file():
            current = None
        else:
            current = _source_sha256(path) if name == "source" else sha256(path)
        if current != entry.get("sha256"):
            return True
    return False


@dataclass
class ClipRecord:
    clip: Path
    clip_id: str
    status: str
    stale: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, clip) -> "ClipRecord":
        clip = Path(clip)
        record = cls(clip, clip.stem, "missing")
        if not clip.is_file():
            return record
        media = sha256(clip)
        # Exception 1: gameplay exports wrote `_gameplay.json` and never `_finish.json`.
        met = {"rendered": True, "finished": _side(clip, "_finish.json").is_file()
               or _side(clip, "_gameplay.json").is_file()}

        qc = _json(_side(clip, "_qc.json"))
        qc_current = bool(qc and qc.get("media_sha256") == media)
        met["qc_pass"] = qc_current and qc.get("status") == "PASS"
        if qc and not qc_current:
            record.stale.append("qc")

        met["seo_ok"] = read_metadata(clip) is not None
        met["covered"] = _side(clip, "_thumb.jpg").is_file()

        review = _json(_side(clip, "_review.json"))
        rejected = bool(review and isinstance(review.get("rejection"), dict))
        review_changed = bool(review and _review_changed(review))
        if review_changed:
            record.stale.append("review")
        approval = review.get("approval") if review else None
        # Exception 2: release_review only accepts its current schema; older reviews are never approved.
        met["approved"] = bool(isinstance(approval, dict) and not review_changed
                               and review.get("schema_version") == SCHEMA_VERSION
                               and approval.get("review_sha256") == _review_digest(review))

        receipt = _json(_side(clip, "_delivery.json"))
        met["delivered"] = bool(receipt and receipt.get("status") == "COMPLETE" and receipt.get("video_id"))

        failure = {"qc_pass": "qc_fail" if qc_current and not met["qc_pass"] else None,
                   "seo_ok": "seo_failed" if _side(clip, "_seo_failed.json").exists() else None}
        record.status = STEPS[0]
        for step in STEPS[1:]:
            if not met[step]:
                record.status = failure.get(step) or record.status
                break
            record.status = step
        if rejected:
            record.status = "rejected"
        return record


def discover(root) -> list[Path]:
    """Every exported clip under root: an mp4 that has an `_edit.json` beside it."""
    return sorted(p for p in Path(root).rglob("*.mp4") if _side(p, "_edit.json").is_file())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args(argv)
    for clip in discover(args.root):
        record = ClipRecord.load(clip)
        line = f"{clip.relative_to(args.root)}  {record.status}  stale={','.join(record.stale) or '-'}"
        if args.compare:
            release = release_status(clip)[0]
            ready = record.status in ("approved", "delivered")
            line += f"  release={release}" + ("  !!" if ready != (release == "READY") else "")
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
