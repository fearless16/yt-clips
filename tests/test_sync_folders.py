"""sync.py without --folder must find the runs inside shorts/<video id>/<run>/."""
import sync


def test_runs_of_both_layouts_are_found(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for run in ("shorts/old_run", "shorts/video/new_run"):
        (tmp_path / run).mkdir(parents=True)
        (tmp_path / run / "clip1.mp4").write_bytes(b"v")
    monkeypatch.setattr("utils.drive_auth.get_drive_service", lambda: object())
    folders = []
    monkeypatch.setattr("utils.drive_auth.find_or_create_folder",
                        lambda service, name, parent=None: folders.append(name) or name)
    assert sync.sync_to_drive(dry_run=True) == ["DRY_RUN_ID"] * 2
    assert folders[2:] == ["old_run", "new_run"]
