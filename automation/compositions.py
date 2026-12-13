"""The Shorts layouts (`export.composition`) and what differs between them.

Adding a layout: one entry here, plus its renderer.
"""

from dataclasses import dataclass
from importlib import import_module
from typing import Callable

COMPOSITION = "cricket-gameplay-split-v1"
STADIUM_COMPOSITION = "cricket-gameplay-stadium-v1"
CENTRE_COMPOSITION = "cricket-centre-16x9-v1"
PORTRAIT_COMPOSITION = "portrait-caption-v1"


@dataclass(frozen=True)
class Composition:
    kind: str                          # "gameplay" needs a cleared recording; "centre" and "portrait" do not
    renderer: str | None = None        # "module:function"; None: export.py draws it
    caption_style: str | None = None   # None: the config decides
    preferred_game: str | None = None  # picked first when the gameplay library has it

    def load_renderer(self) -> Callable | None:
        if self.renderer is None:
            return None
        module, function = self.renderer.split(":")
        return getattr(import_module(module), function)


COMPOSITIONS = {
    COMPOSITION: Composition(
        "gameplay", "automation.gameplay_export:render_gameplay_clip", caption_style="gameplay-hud-v1"),
    STADIUM_COMPOSITION: Composition(
        "gameplay", "automation.gameplay_export:render_gameplay_clip", caption_style="stadium-reference-v1",
        preferred_game="EA Cricket 07"),
    CENTRE_COMPOSITION: Composition("centre", "automation.centre_export:render_centre_clip"),
    PORTRAIT_COMPOSITION: Composition("portrait"),
}
KNOWN_COMPOSITIONS = tuple(COMPOSITIONS)
GAMEPLAY_COMPOSITIONS = tuple(name for name, layout in COMPOSITIONS.items() if layout.kind == "gameplay")
