"""Render one local HTML document to a PNG (shared by thumbnails and B-roll cards).

Deterministic by construction: software Chromium (--disable-gpu), deviceScaleFactor=1,
animations off, fonts from repo files only, document.fonts.ready awaited. Playwright's sync
API is serialised with the caption renderer's lock. Errors carry type and message (A13).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from automation.caption_engine import _PLAYWRIGHT_LOCK  # import only; never edit the caption engine


class RenderUnavailable(RuntimeError):
    """Chromium or Playwright cannot be started; the message keeps the original type and reason."""


class RenderOverflow(ValueError):
    """The content does not fit the box measured by `measure_js`."""


def render_html(html: str, *, size: tuple[int, int], out_png: Path, transparent: bool,
                assets_dir: Path, measure_js: str | None = None) -> dict:
    """Render `html` at `size` to `out_png`. Returns {"sha256", "size", "measure", "chromium_version"}.

    `measure_js` is a JS function expression; a falsy result raises RenderOverflow (the same
    contract as caption_engine.render_transparent_cards_batch). Nothing is clipped silently."""
    out_png, assets_dir = Path(out_png).resolve(), Path(assets_dir).resolve()
    assets_dir.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    page_path = assets_dir / f"_render_{hashlib.sha256(html.encode('utf-8')).hexdigest()[:16]}.html"
    page_path.write_text(html, encoding="utf-8")
    try:
        from playwright.sync_api import sync_playwright
        with _PLAYWRIGHT_LOCK, sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--disable-gpu"])
            try:
                page = browser.new_page(viewport={"width": int(size[0]), "height": int(size[1])},
                                        device_scale_factor=1)
                page.goto(page_path.as_uri(), wait_until="load", timeout=15000)
                page.add_style_tag(content="*{animation:none!important;transition:none!important}")
                page.evaluate("() => document.fonts.ready.then(() => true)")
                measure = page.evaluate(measure_js) if measure_js else None
                if measure_js and not measure:
                    raise RenderOverflow("content does not fit the measured box")
                page.screenshot(path=str(out_png), omit_background=transparent)
                version = browser.version
            finally:
                browser.close()
    except (RenderOverflow, OSError):
        raise
    except Exception as exc:  # Playwright raises its own Error types
        raise RenderUnavailable(f"{type(exc).__name__}: {exc}") from exc
    digest = hashlib.sha256(out_png.read_bytes()).hexdigest()
    return {"sha256": digest, "size": [int(size[0]), int(size[1])], "measure": measure,
            "chromium_version": version}
