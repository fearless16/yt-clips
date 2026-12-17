"""Phase 0 of docs/PLAN-2026-12-17-clip-record.md: a read-only record built from today's sidecars."""
import json
from pathlib import Path

import pytest

from automation.artifacts import atomic_json, sha256
from automation.clip_record import ClipRecord, discover, main
from automation.release_review import _review_digest


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip1.mp4"
    path.write_bytes(b"video-bytes")
    return path


def side(clip: Path, suffix: str, payload=None) -> Path:
    path = clip.with_name(f"{clip.stem}{suffix}")
    if payload is None:
        path.write_bytes(b"x")
    else:
        atomic_json(path, payload)
    return path


def qc(clip, status="PASS", media=None):
    side(clip, "_qc.json", {"status": status, "media_sha256": media or sha256(clip)})


def metadata(clip):
    side(clip, "_metadata.json", {"title": "T", "description": "D"})


def review(clip, *, approve=True, reject=False):
    artifacts = {"media": {"path": str(clip), "sha256": sha256(clip)}}
    payload = {"schema_version": 2, "artifacts": artifacts, "checks": {}, "approval": None, "rejection": None}
    if approve:
        payload["approval"] = {"review_sha256": _review_digest(payload), "mode": "manual"}
    if reject:
        payload["rejection"] = {"reviewer": "owner", "reason": "no"}
    side(clip, "_review.json", payload)


def ready(clip):
    """Every step up to approved."""
    side(clip, "_edit.json", {})
    side(clip, "_finish.json", {})
    qc(clip)
    metadata(clip)
    side(clip, "_thumb.jpg")
    review(clip)


def test_missing_media_is_missing(tmp_path):
    assert ClipRecord.load(tmp_path / "clip1.mp4").status == "missing"


def test_only_media_is_rendered(clip):
    record = ClipRecord.load(clip)
    assert (record.clip_id, record.status, record.stale) == ("clip1", "rendered", [])


def test_finish_sidecar_means_finished(clip):
    side(clip, "_finish.json", {})
    assert ClipRecord.load(clip).status == "finished"


def test_old_gameplay_clip_has_no_finish_sidecar_but_counts_as_finished(clip):
    # Exception 1 (real batch VG3Egu-Ip5Y/2026-12-06): gameplay exports wrote `_gameplay.json`, never `_finish.json`.
    side(clip, "_gameplay.json", {})
    qc(clip)
    assert ClipRecord.load(clip).status == "qc_pass"


def test_matching_qc_pass(clip):
    side(clip, "_finish.json", {})
    qc(clip)
    assert ClipRecord.load(clip).status == "qc_pass"


def test_qc_for_other_bytes_is_stale_and_not_counted(clip):
    side(clip, "_finish.json", {})
    qc(clip, media="0" * 64)
    record = ClipRecord.load(clip)
    assert record.status == "finished"
    assert record.stale == ["qc"]


def test_failed_qc(clip):
    side(clip, "_finish.json", {})
    qc(clip, status="FAIL")
    assert ClipRecord.load(clip).status == "qc_fail"


def test_valid_metadata_means_seo_ok(clip):
    side(clip, "_finish.json", {})
    qc(clip)
    metadata(clip)
    assert ClipRecord.load(clip).status == "seo_ok"


def test_seo_failed_marker_wins_over_metadata(clip):
    side(clip, "_finish.json", {})
    qc(clip)
    metadata(clip)
    side(clip, "_seo_failed.json", {})
    assert ClipRecord.load(clip).status == "seo_failed"


def test_cover_means_covered(clip):
    side(clip, "_finish.json", {})
    qc(clip)
    metadata(clip)
    side(clip, "_thumb.jpg")
    assert ClipRecord.load(clip).status == "covered"


def test_signed_review_means_approved(clip):
    ready(clip)
    assert ClipRecord.load(clip).status == "approved"


def test_review_without_approval_stays_covered(clip):
    ready(clip)
    review(clip, approve=False)
    assert ClipRecord.load(clip).status == "covered"


def test_media_changed_after_review_makes_review_stale(clip):
    ready(clip)
    clip.write_bytes(b"re-rendered")
    qc(clip)  # QC redone for the new bytes, the review was not
    record = ClipRecord.load(clip)
    assert record.status == "covered"
    assert record.stale == ["review"]


def test_review_edited_after_approval_is_not_approved(clip):
    ready(clip)
    path = clip.with_name("clip1_review.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["checks"] = {"full_decode": {"status": "PASS"}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert ClipRecord.load(clip).status == "covered"


def test_legacy_review_schema_is_never_approved(clip):
    # Exception 2 (real batches of 2026-11-27 and 2026-12-06): release_review only accepts its current schema.
    ready(clip)
    path = clip.with_name("clip1_review.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = 1
    payload["approval"] = {"review_sha256": _review_digest(payload), "mode": "manual"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert ClipRecord.load(clip).status == "covered"


def test_deleted_source_stream_makes_the_review_stale(clip):
    # Exception 3 (real batches under input/ that were deleted): the review binds the source stream by hash.
    ready(clip)
    path = clip.with_name("clip1_review.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["artifacts"]["source"] = {"path": str(clip.parent / "gone.mp4"), "sha256": "a" * 64}
    payload["approval"] = {"review_sha256": _review_digest(payload), "mode": "manual"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    record = ClipRecord.load(clip)
    assert (record.status, record.stale) == ("covered", ["review"])


def test_unchanged_source_stream_keeps_the_review(clip):
    ready(clip)
    source = clip.parent / "video.mp4"
    source.write_bytes(b"stream")
    path = clip.with_name("clip1_review.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["artifacts"]["source"] = {"path": str(source), "sha256": sha256(source)}
    payload["approval"] = {"review_sha256": _review_digest(payload), "mode": "manual"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert ClipRecord.load(clip).status == "approved"


def test_rejection_wins(clip):
    ready(clip)
    review(clip, reject=True)
    assert ClipRecord.load(clip).status == "rejected"


def test_complete_receipt_means_delivered(clip):
    ready(clip)
    side(clip, "_delivery.json", {"status": "COMPLETE", "video_id": "abc"})
    assert ClipRecord.load(clip).status == "delivered"


def test_unfinished_receipt_is_not_delivered(clip):
    ready(clip)
    side(clip, "_delivery.json", {"status": "THUMBNAIL_PENDING", "video_id": "abc"})
    assert ClipRecord.load(clip).status == "approved"


def test_unreadable_sidecars_do_not_crash(clip):
    for suffix in ("_finish.json", "_qc.json", "_metadata.json", "_review.json", "_delivery.json"):
        side(clip, suffix).write_text("{not json", encoding="utf-8")
    assert ClipRecord.load(clip).status == "finished"


def test_load_writes_nothing(clip):
    ready(clip)
    before = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in clip.parent.iterdir()}
    ClipRecord.load(clip)
    after = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in clip.parent.iterdir()}
    assert before == after


def test_discover_finds_clips_with_an_edit_sidecar(tmp_path):
    batch = tmp_path / "vid" / "batch"
    batch.mkdir(parents=True)
    for name in ("clip1", "clip2"):
        (batch / f"{name}.mp4").write_bytes(b"v")
        side(batch / f"{name}.mp4", "_edit.json", {})
    (batch / "stray.mp4").write_bytes(b"v")
    assert [p.name for p in discover(tmp_path)] == ["clip1.mp4", "clip2.mp4"]


def test_cli_prints_one_line_per_clip_and_writes_nothing(tmp_path, capsys):
    batch = tmp_path / "vid" / "batch"
    batch.mkdir(parents=True)
    clip = batch / "clip1.mp4"
    clip.write_bytes(b"v")
    side(clip, "_edit.json", {})
    before = sorted(p.name for p in batch.iterdir())
    assert main([str(tmp_path)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and "clip1" in lines[0] and "rendered" in lines[0]
    assert sorted(p.name for p in batch.iterdir()) == before
