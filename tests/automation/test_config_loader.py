"""automation.config loader: missing file and dot-notation access."""

from automation.config import load, get


class TestConfigLoad:
    def test_load_returns_dict(self, tmp_path):
        d = tmp_path / "sub"
        d.mkdir()
        p = d / "config.yaml"
        p.write_text("key: value\nnested:\n  inner: 42\n")
        cfg = load(path=str(p))
        assert isinstance(cfg, dict)
        assert cfg["key"] == "value"

    def test_load_missing_file_returns_empty_dict(self):
        cfg = load(path="/tmp/nonexistent_config_file_xyz.yaml")
        assert cfg == {}

    def test_load_defaults_to_config_yaml(self):
        # Should not crash; config.yaml exists in cwd
        cfg = load()
        assert isinstance(cfg, dict)


class TestConfigGet:
    def test_get_with_dot_notation_returns_value(self, tmp_path):
        d = tmp_path / "sub"
        d.mkdir()
        p = d / "config.yaml"
        p.write_text("paths:\n  input: /data/in\n  output: /data/out\n")
        cfg = load(path=str(p))
        val = get(cfg, "paths.input")
        assert val == "/data/in"

    def test_get_with_missing_key_returns_default(self):
        cfg = {"paths": {"input": "/data/in"}}
        val = get(cfg, "paths.output", default="/tmp/fallback")
        assert val == "/tmp/fallback"

    def test_get_returns_none_when_no_default_and_key_missing(self):
        cfg = {"paths": {"input": "/data/in"}}
        val = get(cfg, "paths.output")
        assert val is None

    def test_get_nested_missing_parent_returns_default(self):
        cfg = {"paths": {"input": "/data/in"}}
        val = get(cfg, "nonexistent.deep.key", default="fallback")
        assert val == "fallback"

    def test_get_empty_config_returns_default(self):
        val = get({}, "anything", default="fallback")
        assert val == "fallback"
