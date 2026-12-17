"""Compact standalone CLI: sync pulls the shelf and its numbers, status reads the store."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from shorts_intelligence.config import RuntimeConfig
from shorts_intelligence.service import sync_shelf
from shorts_intelligence.store import ShortsStore
from shorts_intelligence.youtube_source import YouTubeShortsSource


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(prog="shorts-intelligence")
    parser.add_argument("command", choices=("sync", "status"))
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--pretty", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and emit exactly one JSON document."""
    args = build_parser().parse_args(argv)
    config = RuntimeConfig.from_yaml(args.config)
    if not config.enabled:
        _print({"status": "disabled"}, args.pretty)
        return 0
    with ShortsStore(config.db_path, channel_id=config.channel_id) as store:
        if args.command == "sync":
            result = sync_shelf(store, YouTubeShortsSource(config.source_config()))
        else:
            result = {**store.summary(), "last_snapshot_at": store.last_snapshot_at(),
                      "production_records": store.production_count()}
    _print(result, args.pretty)
    return 0


def _print(payload: dict, pretty: bool) -> None:
    indent = 2 if pretty else None
    separators = None if pretty else (",", ":")
    print(json.dumps(payload, ensure_ascii=False, indent=indent, separators=separators, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
