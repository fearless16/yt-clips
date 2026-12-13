"""utils.config: one shared dict per file, read at call time."""

import ast
from pathlib import Path

from utils.config import fresh_config, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_every_caller_shares_one_dict(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("key: value\n", encoding="utf-8")
    assert load_config(str(path)) == {"key": "value"}
    assert load_config(str(path)) is load_config(str(path))


def test_missing_or_empty_file_is_an_empty_config(tmp_path):
    (tmp_path / "empty.yaml").write_text("", encoding="utf-8")
    assert load_config(str(tmp_path / "missing.yaml")) == {}
    assert load_config(str(tmp_path / "empty.yaml")) == {}


def test_fresh_config_rereads_then_restores_the_shared_dict(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("n: 1\n", encoding="utf-8")
    before = load_config(str(path))
    path.write_text("n: 2\n", encoding="utf-8")
    with fresh_config():
        assert load_config(str(path)) == {"n": 2}
    assert load_config(str(path)) is before


def test_no_module_keeps_a_copy_of_the_config_from_import_time():
    """A copy made at import misses source-scoped runs and the dry-run sandbox."""
    files = [p for folder in ("automation", "utils", "shorts_intelligence") for p in (ROOT / folder).rglob("*.py")]
    offenders = []
    for path in [*files, *ROOT.glob("*.py")]:
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and any(
                    isinstance(x, ast.Call) and getattr(x.func, "id", None) == "load_config" for x in ast.walk(node)):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders
