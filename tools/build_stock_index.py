"""Add new stock images to assets/stock/cricket_stock_index.json.

Usage:
    .venv\\Scripts\\python.exe tools/build_stock_index.py [--stock-dir DIR]

Existing entries are never changed: tags there came from a person looking at
the picture. New Pexels files arrive untagged and disabled until someone tags
them. New Wikimedia files get tags from their file names but stay disabled,
because their licences (often CC BY-SA, attribution required) are not
recorded yet.
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "assets/stock/cricket_stock_index.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# A keyword scrape for "bowler" pulled in hats, cars and people named Bowler.
NOT_CRICKET = re.compile(r"bowler[_ ]hat|land[_ ]rover|wildcat|grant[_ ]bowler|jim[_ ]bowler|"
                         r"chaplin|tux|logo|wisconsin|hillstrom|clifford|russell[_ ]bowler|"
                         r"chris[_ ]barnes|white[_ ]tie|salomon|2021[_ ]bowler|bowler[_ ]-front", re.I)
NAME_TAGS = [
    (re.compile(r"stadium|ground|oval|lord|pavilion|maidan", re.I), "stadium"),
    (re.compile(r"crowd|spectator|fans?\b|stand\b", re.I), "crowd"),
    (re.compile(r"ball", re.I), "ball"),
    (re.compile(r"bowl", re.I), "bowling"),
    (re.compile(r"bat(ting|sman|ter)?\b|hit[_ ]for[_ ]six|drive", re.I), "batting"),
    (re.compile(r"six", re.I), "big_shot"),
    (re.compile(r"kit|pads|gloves|cap\b|helmet", re.I), "gear"),
    (re.compile(r"nets?\b", re.I), "nets"),
    (re.compile(r"streetside|street|gully|beach", re.I), "gully"),
    (re.compile(r"\b1[89]\d\d\b|_1[89]\d\d|c\._1900|fenton|intercolonial", re.I), "vintage"),
    (re.compile(r"match|cc[_ ]v[_ ]|v[_ ].*cricket", re.I), "match"),
]


def name_tags(name):
    return sorted({tag for pattern, tag in NAME_TAGS if pattern.search(name)})


def new_entry(name):
    lower = name.lower()
    if "pexels" in lower:
        return {"source": "pexels", "license": "Pexels License (free use, no attribution required)",
                "tags": [], "enabled": False, "reason": "untagged: look at it and add tags"}
    if NOT_CRICKET.search(name) or "cricket" not in lower and not re.search(r"lord|oval", lower):
        return {"source": "wikimedia", "license": "unverified", "tags": [], "enabled": False,
                "reason": "not cricket (keyword-scrape noise)"}
    tags = name_tags(name)
    return {"source": "wikimedia", "license": "unverified", "tags": tags or ["match"],
            "enabled": False, "tagged_by": "file name",
            "reason": "licence not recorded; many Commons files need attribution"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock-dir", default=str(Path.home() / "CricketStockImages"))
    args = parser.parse_args()
    index = json.loads(INDEX.read_text(encoding="utf-8")) if INDEX.exists() else {}
    added = 0
    for path in sorted(Path(args.stock_dir).iterdir()):
        if path.suffix.lower() in IMAGE_SUFFIXES and path.name not in index:
            index[path.name] = new_entry(path.name)
            added += 1
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(index, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    enabled = sum(1 for entry in index.values() if entry.get("enabled"))
    print(f"{len(index)} images in index ({added} new), {enabled} enabled")


if __name__ == "__main__":
    main()
