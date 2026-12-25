"""Batch API for thumbs-v1: sidecars in, ranked cover variants + the installed rank-1 cover out."""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from automation.artifacts import atomic_json, sha256
from automation.html_render import RenderOverflow
from automation.ranker.metrics_image import face_sharpness, title_contrast
from automation.thumbs.cutout import Cutout, CutoutFailed, cut_host
from automation.thumbs.frames import (CoverError, CoverTextInvalid, FrameCandidate, NoUsableFrame,  # noqa: F401
                                      choose_templates, pick_frames, pick_stream_frames)
from automation.thumbs.render import cover_words, render_cover
from automation.thumbs.settings import CANVAS, resolve
from utils.logger import get_logger

ENGINE = "thumbs-v1"
CLIP = "clip"
STREAM = "whole stream"
log = get_logger("thumbnail")


@dataclass
class CoverBatchResult:
    variants: list[dict]
    ranking: dict
    installed: str
    thumb: Path
    cover_json: Path
    rank_json: Path
    covers_dir: Path
    errors: list[str] = field(default_factory=list)


def _text_metrics(png: Path, design: dict) -> dict:
    """Contrast of the weakest title line and the share of the canvas the lines cover (lines may be far apart)."""
    with Image.open(png) as im:
        bgr = np.asarray(im.convert("RGB"))[:, :, ::-1]
    cw, ch = design["canvas"]
    boxes = design["title_boxes"]
    return {"title_contrast": round(min(title_contrast(np.ascontiguousarray(bgr[y:y + h, x:x + w]))
                                        for x, y, w, h in boxes), 3),
            "text_area_ratio": round(sum(w * h for _, _, w, h in boxes) / (cw * ch), 4)}


class _Cuts:
    """One cutout per frame, shared by all templates; a failed one keeps its reason."""

    def __init__(self):
        self._done: dict[str, Cutout | CutoutFailed] = {}

    def get(self, frame: FrameCandidate) -> Cutout:
        if frame.path not in self._done:
            try:
                self._done[frame.path] = cut_host(frame.path, frame.window, frame.face, head_span=frame.head_span)
            except CutoutFailed as exc:
                self._done[frame.path] = exc
        got = self._done[frame.path]
        if isinstance(got, CutoutFailed):
            raise got
        return got


def _ocr_similarity(png: Path, text: str, feed: tuple[int, int], boxes: list[list[int]]) -> float:
    """EasyOCR (cpu) reading of the title lines, with the cover at feed size, vs the cover text. Only the lines:
    decoration with letters (newsprint) is not part of the title."""
    from automation import cover_frames as cf
    with Image.open(png) as im:
        k = feed[0] / im.width
        small = np.asarray(im.convert("RGB").resize(feed, Image.Resampling.LANCZOS))
    lines = [small[max(0, int(y * k) - 5):int((y + h) * k) + 6, max(0, int(x * k) - 6):int((x + w) * k) + 7]
             for x, y, w, h in boxes]
    read = " ".join(word for line in lines
                    for word in cf._reader().readtext(np.ascontiguousarray(line), detail=0, paragraph=False,
                                                           mag_ratio=3))
    norm = lambda s: re.sub(r"[^A-Z0-9]", "", s.upper())
    want, got = norm(text), norm(read)
    return round(difflib.SequenceMatcher(None, want, got).ratio(), 3) if want else 0.0


def _jpeg(png: Path, dest: Path, quality: int, max_bytes: int) -> int:
    with Image.open(png) as im:
        rgb = im.convert("RGB")
    for q in range(quality, 59, -4):
        buffer = io.BytesIO()
        rgb.save(buffer, "JPEG", quality=q, optimize=True, subsampling=0)
        if buffer.tell() <= max_bytes:
            dest.write_bytes(buffer.getvalue())
            return q
    raise CoverError(f"cover JPEG cannot fit {max_bytes} bytes at quality >= 60")


def _seed(source: Path, stem: str) -> int:
    st = source.stat()
    key = f"{source.resolve()}|{st.st_size}|{st.st_mtime_ns}|{stem}|cover"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _default_rank(variants: list[dict]) -> dict:
    from automation.ranker.rank import rank_variants
    return rank_variants(variants, kind="cover")


def _settle_ties(order: list[str], scores: dict, variants: list[dict], margin: float) -> tuple[list[str], bool]:
    """Design scores within `margin` of the best are one tie (one misread OCR letter is worth 0.0125), and the
    ranker has no face-expression metric: the better host frame (eyes, smile, gaze, sharpness) goes first."""
    top = scores.get(order[0]) if order else None
    if top is None:
        return order, False
    face = {v["variant_id"]: v["metrics"]["frame_score"] for v in variants}
    tied = [vid for vid in order if vid in scores and top - scores[vid] <= margin]
    settled = sorted(tied, key=lambda vid: -face[vid]) + [vid for vid in order if vid not in tied]
    return settled, settled != order


def _rank(variants: list[dict], rank_fn: Callable | None, tie_margin: float = 0.0) -> dict:
    """Ranker decides which variant installs (A5). Falls back to (-frame_score, t, variant_id) and records why."""
    try:
        result = _default_rank(variants) if rank_fn is None else rank_fn(variants, kind="cover")
        order = list(result["order"])
        if sorted(order) != sorted(v["variant_id"] for v in variants):
            raise ValueError(f"ranker order does not cover the variants: {order}")
        scores = result.get("scores", {}) or {}
        order, moved = _settle_ties(order, scores, variants, tie_margin)
        return {"order": order, "method": result.get("method", "ranker-v1") + ("+frame-score-tiebreak" if moved else ""),
                "weights_version": result.get("weights_version", "w1"), "scores": scores}
    except Exception as exc:                       # A13: keep the reason, still decide deterministically
        order = [v["variant_id"] for v in sorted(
            variants, key=lambda v: (any(x is False for x in v["hard"].values()),
                                     -v["metrics"]["frame_score"], v["frame_t"], v["variant_id"]))]
        reason = "ImportError" if isinstance(exc, ImportError) else f"{type(exc).__name__}: {exc}"
        return {"order": order, "method": f"frame-score-fallback: {reason}", "weights_version": None, "scores": {}}


def _read_json(path: Path, what: str) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CoverError(f"{what} unreadable: {type(exc).__name__}: {exc}") from exc


def _searches(s: dict, stream: bool):
    """(name, from the whole stream?, changed settings). A later search runs only when the ones before it gave no cover."""
    loose = {k: max(s[k], s[f"loose_{k}"]) for k in ("max_upscale", "max_shift")}
    limits = [("", {})] + ([(", looser layout", loose)] if any(s[k] != v for k, v in loose.items()) else [])
    for whole in ((True, False) if stream and s["stream_frames"] else (False,)):
        for note, changed in limits:
            yield (STREAM if whole else CLIP) + note, whole, changed


def _used_times(clip: Path, source: Path) -> list[float]:
    """Cover frames that other clips of this stream already show: two Shorts must not get the same picture."""
    used = []
    for path in sorted(clip.parent.parent.glob("*/*_cover.json")):
        if path == clip.with_name(f"{clip.stem}_cover.json"):
            continue
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if Path(row["source_path"]).resolve() == source.resolve():
                used.append(float(row["selected"]["t"]))
        except (OSError, ValueError, KeyError, TypeError):      # an old or half-written sidecar: nothing to avoid
            continue
    return used


def _usable(cands: list[FrameCandidate], search: str, s: dict) -> list[FrameCandidate]:
    feasible = [c for c in cands if c.layout]
    if not feasible:
        faces = sum(1 for c in cands if c.face)
        raise NoUsableFrame(f"no frame has a clean host layout ({faces}/{len(cands)} frames show a face; "
                            "overlay mask or face size leaves no window)")
    if search.startswith(STREAM):                        # another person may be on screen there
        feasible = [c for c in feasible if c.host_similarity is None or c.host_similarity >= s["host_threshold"]]
        if not feasible:
            raise NoUsableFrame("the clean frames show somebody else, not the host")
    return feasible


def _draw(feasible: list[FrameCandidate], templates: list[str], cover_text: str, n: int, covers_dir: Path, work: Path,
          s: dict, errors: list[str]) -> tuple[list[dict], RenderOverflow | None]:
    """Up to `n` variants, best frame first, and the overflow when the words fit no template at all.
    `errors` collects why a frame or template was passed over."""
    picked = []
    for relax in (False, True):
        for c in feasible:
            if len(picked) < n and c not in picked and (
                    relax or all(abs(c.t - p.t) >= s["min_variant_gap_s"] for p in picked)):
                picked.append(c)
    rows, cuts, overflows = [], _Cuts(), []
    for template in templates:                       # best frame first; the rest of the list only replaces a failure
        if len(rows) == n:
            break
        vid = f"v{len(rows) + 1:02d}"
        png = covers_dir / f"{vid}.png"
        start_at = len(rows) % len(picked)
        frame = design = None
        turns = picked[start_at:] + picked[:start_at] + [c for c in feasible if c not in picked]
        # Whole hair first (owner, 2026-12-12); a frame that cuts it is used only when no other works.
        for frame, whole in [(c, True) for c in turns] + [(c, False) for c in turns]:
            try:
                design = render_cover(template, frame, cover_text, out_png=png, settings={**s, "free_hair": whole},
                                      work_dir=work / f"{vid}-{template}", cut=cuts.get(frame))
                break
            except CutoutFailed as exc:              # this frame does not suit this template: take the next one
                errors.append(f"{template} t={frame.t}: CutoutFailed: {exc}")
            except RenderOverflow as exc:            # the words do not fit this template on any frame
                overflows.append(exc)
                errors.append(f"{template}: RenderOverflow: {exc}")
                break
        if design is None:
            continue
        kept = covers_dir / f"frame_{vid}.jpg"
        shutil.copyfile(frame.path, kept)
        fx, fy, fw, fh = design["face_box"]
        metrics = {                                  # without the chin: a template's own edges there are not sharpness
            "face_sharpness": face_sharpness(png, [fx, fy, fw, round(fh * .8)]), "upscale": design["upscale"],
            **_text_metrics(png, design),
            "safe_area_violation_px": max(0, design["title_bottom"] - design["safe_bottom"]),
            "word_count": len(cover_words(cover_text)),
            "eyes_open": round(frame.eyes_open, 3), "gaze_down": round(frame.gaze_down, 3),
            "yaw": round(frame.yaw, 3), "energy": round(frame.energy, 3),
            "face_frac": round(frame.face_frac, 3), "frame_score": round(frame.score, 4),
        }
        if s["legibility_ocr"]:
            metrics["ocr_similarity"] = _ocr_similarity(png, cover_text, tuple(s["feed_size"]),
                                                       design["title_boxes"])
        rows.append({"variant_id": vid, "template": template, "frame_t": frame.t, "png": str(png),
                     "sha256": design["sha256"], "metrics": metrics, "layout": design["layout"],
                     "frame": str(kept), "design": design, "evidence": frame.evidence(),
                     "hard": {"chat_free": frame.overlay_mask_coverage == 0.0,
                              "host_match": None if frame.host_similarity is None
                              else frame.host_similarity >= s["host_threshold"]}})
    return rows, overflows[0] if len(overflows) == len(templates) else None


def build_covers(clip: Path, *, variants: int = 3, fmt: str = "9:16", rank_fn: Callable | None = None,
                 settings: dict | None = None, output_jpg: Path | None = None,
                 evidence_path: Path | None = None, host_fn: Callable | None = None,
                 picker: Callable | None = None, stream_picker: Callable | None = None) -> CoverBatchResult:
    """Reads <clip>_edit.json + <clip>_metadata.json; writes <stem>_covers/vNN.png,
    <stem>_cover_rank.json, and installs the rank-1 variant as <stem>_thumb.jpg + <stem>_cover.json
    (names bound by release review). The frame comes from the whole stream, and from the clip itself when the stream
    gives none; a caller with its own `picker` gets the clip only, unless it brings a `stream_picker` too. `output_jpg`/`evidence_path` let thumbnail.py stage the install."""
    from automation.clip_selection.content_type import classify_content_type
    s = resolve(settings)
    clip = Path(clip)
    if fmt not in CANVAS:
        raise CoverError(f"unsupported format {fmt!r}")
    edit = _read_json(clip.with_name(f"{clip.stem}_edit.json"), "edit sidecar")
    meta = _read_json(clip.with_name(f"{clip.stem}_metadata.json"), "metadata sidecar")
    source = Path(edit["source_path"])
    start, end = float(edit["source_start"]), float(edit["source_end"])
    if not source.is_file() or start < 0 or end <= start:
        raise CoverError("invalid source/range for cover")
    cover_text = str(meta.get("cover_text") or "").strip()
    cover_words(cover_text)                                        # CoverTextInvalid before any decode
    ctype = classify_content_type(" ".join(str(x) for x in (
        meta.get("title"), cover_text, meta.get("description"), edit.get("text")) if x))
    templates = choose_templates(ctype, s["templates"])
    seed = _seed(source, clip.stem)

    covers_dir = clip.with_name(f"{clip.stem}_covers")
    had_covers = covers_dir.exists()
    scratch = Path(tempfile.mkdtemp(prefix=f".{clip.stem}-frames-", dir=clip.parent))
    work = Path(tempfile.mkdtemp(prefix=f".{clip.stem}-render-", dir=clip.parent))
    try:
        covers_dir.mkdir(exist_ok=True)
        rows, errors, overflow, search = [], [], None, ""
        stream_picker = stream_picker or (None if picker else pick_stream_frames)
        for number, (search, whole, limits) in enumerate(_searches(s, stream_picker is not None)):
            tried, folder = {**s, **limits}, scratch / str(number)
            try:
                if whole:
                    cands = stream_picker(source, scratch=folder, seed=seed, settings=tried, host_fn=host_fn,
                                          avoid=_used_times(clip, source))
                else:
                    cands = (picker or pick_frames)(source, start, end, count=int(tried["frames"]), scratch=folder,
                                                    seed=seed, settings=tried, host_fn=host_fn)
                rows, overflow = _draw(_usable(cands, search, tried), templates, cover_text, max(1, int(variants)),
                                       covers_dir, work / str(number), tried, errors)
            except NoUsableFrame as exc:
                errors.append(f"{search}: {exc}")
            except subprocess.SubprocessError as exc:    # a damaged spot in the stream must not cost the clip its cover
                if not whole:
                    raise
                errors.append(f"{search}: {type(exc).__name__}: {exc}")
            if rows or overflow:                         # other frames do not make the words shorter
                break
        if not rows:
            if not had_covers:
                shutil.rmtree(covers_dir, ignore_errors=True)
            reasons = "; ".join(errors if len(errors) <= 8 else errors[:4] + ["..."] + errors[-3:])
            if overflow:
                raise CoverTextInvalid(f"RenderOverflow: {reasons}") from overflow
            raise NoUsableFrame(f"no cover from the whole stream or this clip: {reasons}")
        if search not in (STREAM, CLIP):
            log.info("Cover of %s comes from the search '%s' (t=%s s)", clip.name, search,
                     ", ".join(f"{r['frame_t']:.0f}" for r in rows))
        whole = [r for r in rows if not r["design"].get("hair_cut_by_frame")] or rows
        ranking = _rank([{"variant_id": r["variant_id"], "metrics": r["metrics"], "hard": r["hard"],
                          "frame_t": r["frame_t"]} for r in rows], rank_fn, float(s["rank_tie_margin"]))
        winner = next(r for vid in ranking["order"] for r in whole if r["variant_id"] == vid)

        thumb = Path(output_jpg) if output_jpg else clip.with_name(f"{clip.stem}_thumb.jpg")
        quality = _jpeg(Path(winner["png"]), thumb, int(s["jpeg_quality"]), int(s["jpeg_max_bytes"]))
        rank_json = clip.with_name(f"{clip.stem}_cover_rank.json")
        public = [{k: r[k] for k in ("variant_id", "template", "frame_t", "png", "sha256", "metrics",
                                     "layout", "hard")} for r in rows]
        atomic_json(rank_json, {
            "schema_version": 1, "engine": ENGINE, "format": fmt, "variants": public,
            "ranking": {"order": ranking["order"], "method": ranking["method"],
                        "weights_version": ranking["weights_version"], "scores": ranking["scores"]},
            "installed": winner["variant_id"], "review_status": "NOT CHECKED", "content_type": ctype,
            "skipped": errors, "seed": seed, "chromium_version": winner["design"]["chromium_version"]})
        cover_json = Path(evidence_path) if evidence_path else clip.with_name(f"{clip.stem}_cover.json")
        atomic_json(cover_json, {
            "engine": ENGINE, "source_path": str(source.resolve()), "variant": winner["variant_id"],
            "selected": winner["evidence"], "window": winner["evidence"]["window"],
            "overlay_mask_coverage": winner["evidence"]["overlay_mask_coverage"], "text": cover_text,
            "cover_sha256": sha256(thumb),      # another picture in its place is a person's: seo._cover_evidence
            "content_type": ctype, "template": winner["template"], "jpeg_quality": quality, "frame_search": search,
            "ranking_method": ranking["method"], "review_status": "NOT CHECKED",
            "selection_method": "thumbs-v1: fixed-grid frames, MediaPipe face + CRAFT overlay mask; "
                                "ranking is not editorial approval",
            "design": winner["design"], "rank_file": rank_json.name})
        return CoverBatchResult(public, ranking, winner["variant_id"], thumb, cover_json, rank_json,
                                covers_dir, errors)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
