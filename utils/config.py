"""config.yaml, read at call time through one shared, cached dict.

Call ``load_config()`` inside the function that needs a setting. A copy kept at
import time misses a source-scoped run and the dry run's sandbox.
"""
from contextlib import contextmanager
from pathlib import Path

import yaml

_cache: dict[str, dict] = {}


def load_config(path: str = "config.yaml") -> dict:
    """The parsed file. The same path always returns the same dict."""
    if path not in _cache:
        config_path = Path(path)
        if config_path.exists():
            _cache[path] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        else:
            # print: the logger reads this file too, so it may not exist yet.
            print(f"⚠️ Warning: Config file not found at {config_path}. Using empty defaults.")
            _cache[path] = {}
    return _cache[path]


@contextmanager
def fresh_config():
    """Forget the loaded files inside the block, then restore them (dry run, tests)."""
    saved = dict(_cache)
    _cache.clear()
    try:
        yield
    finally:
        _cache.clear()
        _cache.update(saved)
