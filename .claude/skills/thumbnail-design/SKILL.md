---
name: thumbnail-design
description: How yt-clips Shorts covers/thumbnails must look and what files they produce — host cut out of a stream frame (full hair, jacket running behind the title) inside one of 5 HTML/SVG templates (glow, burst, neon, newspaper, poster), 3 ranked variants, exact output files and checks, and how to upgrade or add a template. Use when changing automation/thumbs, cover text, templates, or reviewing any cover. Load local-model-operating-manual and shorts-automation-guardrails first.
---

# Thumbnail design (Shorts covers)

## Owner's brief (decided 2026-12-12, do not re-ask)
- Five permanent styles, made from the owner's reference sheet. They stay; the owner will ask for upgrades over time.
- The host is CUT OUT of one stream frame: full hair and face in frame, natural face, jacket running to both canvas edges
  and on behind the title. Never a visible chest cut or a straight body edge. A frame that cuts the hair is used only when
  no other frame works; a panel beside the head costs only its own columns (`frames.plan_layout` → `head_span`).
- No pink or purple. Big condensed italic title, slightly tilted, readable at phone-feed size.
- No real cricketer faces. The owner's photos (`photos/`, `C:\Users\user\Pictures\my photos`) are identity REFERENCE only.
- Everything is our own HTML/CSS/SVG; copy nothing from other channels. No CDN.
- Cover words: Roman Hinglish, one whole phrase of 3-6 words and at most 30 characters (`COVER_MAX_WORDS`, `COVER_MAX_CHARS` in
  `automation/artifacts.py`; code counts, the LLM miscounts). How to write them: `content-quality-playbook` section 3b.

## The five templates (`automation/thumbs/templates/<name>.html`)
| Name | Look | First choice for |
|---|---|---|
| `burst` | yellow halftone, speed rays, sticker outline, red spiky burst | moment |
| `newspaper` | own grey newsprint collage, red strip + white torn paper | debate, news |
| `poster` | yellow, giant black word BEHIND the head, black torn slab | comedy |
| `glow` | black, orange light and edge light, silver line + yellow brush strip | second for moment/debate |
| `neon` | navy grid, neon ring, blue edge light, two neon boxes | second for news |

The order per content type is `TEMPLATE_ORDER` in `frames.py`. `thumbnail.thumbs.templates: [glow, poster]` in `config.yaml`
uses only those.

### Upgrade or add a template
1. Edit only its HTML file. The JSON spec sets the host: `hair_top` (y), `head` (hair-to-chin px), `chin_max`, `outline`
   (white sticker px, 0 = none), `needs_free_hair` (skip frames that cut the hair).
2. `draw(K, C)` paints `back` and `front`. `C` has `lines`, `hair`, `chin`, `face`, `seed`. Shared shapes (torn paper, brush,
   burst, halftone, title fitting) live in `kit.js`; a change there changes every template.
3. Return the title object from `K.title`/`K.finish` (or null when it does not fit). Keep all art left, right and under the chin;
   nothing but the title line of `poster` may go behind the head, and nothing may cover the face.
4. A new file also needs a place in all four lists of `TEMPLATE_ORDER`; a test checks that.
5. Run the proof commands, then look at the PNGs at 1080x1920 and 270x480.

### Where the frame comes from (owner 2026-12-25: "any frame of the whole video")
1. `frames.scan_stream` looks at 240 frames of the WHOLE stream (`stream_frames`; 0 = clip only) and keeps the good faces: head not bent down,
   eyes open, mouth closed, no hand or popup over the face. Eyes to the lens and room for the hair go first, then the expression score.
2. The best 24 go through the slow overlay check, and the next 24 (3 times at most) while fewer than 6 heads are free of panels.
3. Another clip's cover moment (30 s around it) is not used again. The second clip of a stream reuses the scan.
4. Nothing found: the same with the looser layout, then the clip itself, then the clip with the looser layout.
   `_cover.json["frame_search"]` names the search that worked.

**Do not trust the `look_down` blendshape for the eyes:** it says 0.06 while he smiles at the chat. Use `gaze_up` (iris height between the eye
corners: chat 0.03-0.07, lens 0.08-0.11), `lid` and `pitch` from `cover_frames.analyse_face`.

**Light:** `render.match_skin` brings the skin to the median of the owner's own photos (Lab L 64, b 21; the streams give L 38-54, b 9-16, which
was the "black" face). Never past the photos, light and warmth only, never the shape of the face; hair, beard and black clothes stay black.

How the cutout works: `frames.plan_layout` finds the clean window (no chat/panels), `cutout.cut_host` separates the host with
MediaPipe `selfie_multiclass_256x256.tflite`, `complete_body` carries the jacket below the last source row,
`render.place_host` sets size and position. A bad cutout raises `CutoutFailed` and the engine tries the next frame; the
reasons are in `_cover_rank.json["skipped"]`.

## Hard rules (testable)
| Rule | Value | Source |
|---|---|---|
| Host size | upscale <= 1.3x of the source pixels (4K streams land at 0.6-0.7x); head <= 1000 px, else the next frame. Only when no frame passes: again with 1.5x | plan B1; `settings.py` |
| Format | 9:16 only; the unused 16:9 layouts were removed | owner 2026-12-12 |
| Near-tie | ranker scores within 0.02 are a tie; the better host frame (eyes, smile, gaze) installs | one misread OCR letter = 0.0125 |
| Canvas | 9:16 = 1080x1920 (delivered). YouTube recommends 2160x3840 for Shorts; we render 1080x1920 today | thumbnail-design research |
| Title safe area | nothing below y=1580 on 9:16, no line over the face | cover_design.TEXT_BOTTOM |
| Chat/overlay | the frame must be chat-free (cover_frames chat-free check stays) | cover_frames.py |
| Fonts | OFL only: Anton (`assets/fonts/anton`, OFL.txt beside it) | research (OFL verified) |
| Determinism | fixed timestamp grid; ties by (t, variant_id); deviceScaleFactor=1; await document.fonts.ready; Chromium --disable-gpu | architecture spec D6 |
| Background removal | `selfie_multiclass_256x256.tflite` (Apache 2.0 per its litert-community model card; Google's own page names no licence). Do NOT use rembg's default model (non-commercial) | research |
| Template choice | pure function of content type (`choose_templates`), config list overrides | `frames.py` |

Design numbers (face 25-33% of frame, 4.5:1 contrast, stroke widths) are OPINION-derived: keep them as config
values and let the ranker eval move them; do not present them as facts.

## Shorts cannot be A/B tested
YouTube Test & Compare is long-form desktop only (up to 3 variants, winner by watch-time share). For Shorts the
ranker DECIDES which variant installs.

## Anti-patterns seen here
- Building a style completely before the owner saw a still: the blur-melt covers were thrown away (pink, hair cut, chest edge).
- Judging at full size only. At 270x480 most problems show at once, so look there first.
- A word limit that removes who and why ("MI Support Nahi"). Try a limit on 5 real titles first.
- Reading every variant PNG one by one. Make one contact sheet, read it once, write down what you saw.
- `test_thumbs_engine.py` is the slowest test file (about 49 s). Run it after a template or engine change, not after a text change.

## Output requirements (pin-point)
For each clip `<stem>`:
- `<stem>_covers/v01.png ... v03.png` (the variants)
- `<stem>_cover_rank.json`: `{"schema_version":1,"engine":"thumbs-v1","format":"9:16","variants":[{"variant_id","template","frame_t","png","sha256","metrics":{}}],"ranking":{"order":[...],"method":"ranker-v1","weights_version":"w1"},"installed":"vNN","review_status":"NOT CHECKED"}`
- `<stem>_thumb.jpg` (<= 2 MB) and `<stem>_cover.json` — names bound by release review; do not rename.
- Failure: a `CoverError` subclass with `type(exc).__name__: message` in `ThumbnailBatchResult.failures`;
  the Short is then **not uploaded** (`thumbnail.required`, register C8). Never invent a fallback image silently.
- An existing `<stem>_thumb.jpg` is never redrawn. Only `retry_failed_seo` retires one, when it writes other cover words (old files go to
  `.review-archive`). `_cover.json["cover_sha256"]` marks the picture as machine-drawn: a cover you place by hand is kept, and so are its words.
  Changing `cover_text` by hand still leaves the old words on the picture: compare it with `_cover.json["text"]`.

## Proof commands
```powershell
.venv\Scripts\python.exe -m pytest tests/automation/test_thumbs_engine.py -q
.venv\Scripts\python.exe tools\rank_variants.py --eval
```
Then LOOK at 3 real rendered covers (Read the PNG) at full size and at 270x480 before claiming it looks good.
