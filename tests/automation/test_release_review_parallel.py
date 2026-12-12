"""Point 7: one source hash per run, and prepare_review is safe to run on 4 threads."""
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from automation import release_review
from automation.artifacts import atomic_json
from automation.release_review import prepare_review, release_status, sha256


@pytest.fixture(autouse=True)
def _fresh_memo():
    release_review.clear_source_hashes()
    yield
    release_review.clear_source_hashes()


def _clip(directory, name, source):
    clip = directory / f"{name}.mp4"
    clip.write_bytes(f"encoded {name}".encode())
    clip.with_name(f"{name}_thumb.jpg").write_bytes(b"cover " + name.encode())
    atomic_json(clip.with_name(f"{name}_metadata.json"),
                {"title": f"Premise {name}", "description": f"Context {name}"})
    atomic_json(clip.with_name(f"{name}_qc.json"), {"status": "PASS", "media_sha256": sha256(clip)})
    atomic_json(clip.with_name(f"{name}_edit.json"), {
        "schema_version": 1, "source_path": str(source), "source_start": 10.0, "source_end": 30.0,
        "completeness": {"status": "PASS", "method": "text_only", "reason": "setup and payoff",
                         "source_range": [10.0, 30.0]}})
    return clip


def test_source_is_hashed_once_for_many_clips_on_many_threads(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"a large source stream" * 100)
    clips = [_clip(tmp_path, f"clip{n}", source) for n in range(1, 5)]
    real = release_review.sha256
    hashed = []

    def counting(path):
        hashed.append(str(path))
        return real(path)

    monkeypatch.setattr(release_review, "sha256", counting)
    with ThreadPoolExecutor(4) as pool:
        payloads = list(pool.map(lambda c: prepare_review(c, source), clips))
    assert sum(p.endswith("source.mp4") for p in hashed) == 1
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    assert all(p["artifacts"]["source"]["sha256"] == expected for p in payloads)


def test_changed_source_is_hashed_again(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"one")
    first = release_review._source_sha256(source)
    source.write_bytes(b"one and more")  # size changes -> new key
    assert release_review._source_sha256(source) != first
    assert release_review._source_sha256(source) == hashlib.sha256(b"one and more").hexdigest()


def test_parallel_prepare_equals_serial_and_writes_only_own_files(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source fixture")
    clips = [_clip(tmp_path, f"clip{n}", source) for n in range(1, 5)]
    with ThreadPoolExecutor(4) as pool:
        parallel = list(pool.map(lambda c: prepare_review(c, source, mode="auto"), clips))
    assert {p.name for p in tmp_path.glob("*_review.json")} == {f"clip{n}_review.json" for n in range(1, 5)}
    before = {c.name: c.with_name(f"{c.stem}_review.json").read_bytes() for c in clips}
    release_review.clear_source_hashes()
    serial = [prepare_review(c, source, mode="auto") for c in clips]  # idempotent: nothing is rewritten
    after = {c.name: c.with_name(f"{c.stem}_review.json").read_bytes() for c in clips}
    assert before == after
    for par, ser in zip(parallel, serial):
        assert release_review._review_digest(par) == release_review._review_digest(ser)
    assert all(release_status(c) == ("READY", []) for c in clips)
    for clip, payload in zip(clips, parallel):
        assert payload["artifacts"]["media"]["path"] == str(clip.resolve())


def test_concurrent_archive_of_stale_reviews_keeps_one_archive_per_clip(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source fixture")
    clips = [_clip(tmp_path, f"clip{n}", source) for n in range(1, 5)]
    for clip in clips:
        prepare_review(clip, source)
    for clip in clips:  # every artifact changes -> every review is archived and rebuilt together
        atomic_json(clip.with_name(f"{clip.stem}_metadata.json"), {"title": "Changed", "description": "Changed"})
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda c: prepare_review(c, source), clips))
    archive = tmp_path / ".review-archive"
    for clip in clips:
        assert len(list(archive.glob(f"{clip.stem}_review.*.json"))) == 1
        assert json.loads(clip.with_name(f"{clip.stem}_review.json").read_text(encoding="utf-8"))["schema_version"] == 2
