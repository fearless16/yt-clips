"""Every font file the renderers use, so a missing one is named before the long stages start."""

import os
from pathlib import Path

_BUNDLED = Path(__file__).resolve().parents[1] / "assets" / "fonts"
_WINDOWS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

ANTON = _BUNDLED / "anton" / "Anton-Regular.ttf"           # captions, covers, newspaper cards
OXANIUM = _BUNDLED / "oxanium" / "Oxanium-Variable.ttf"    # caption cards, value cards
# Installed with Windows and licensed to it, so not copied into the repository.
ARIAL_BLACK = _WINDOWS / "ariblk.ttf"
ARIAL_BOLD = _WINDOWS / "arialbd.ttf"
EMOJI = _WINDOWS / "seguiemj.ttf"

BUNDLED = (ANTON, OXANIUM)
EFFECTS = (ARIAL_BOLD, EMOJI)


def missing(fonts) -> list[str]:
    return [str(font) for font in fonts if not font.is_file()]
