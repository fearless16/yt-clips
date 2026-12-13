r"""Premiere Pro handoff for a rendered long-form edit.

    .venv\Scripts\python.exe -m automation.longform.premiere longform/<source id>/<edit id>

Writes premiere.xml (FCP7 XML, the format Premiere imports) next to longform.mp4: one
1920x1080 30 fps sequence, cut at every chapter, with a marker per chapter. Open it with
File > Import in Premiere, or with the premiere-editor agent in OpenCode.
The clips point at the finished longform.mp4, so a cut can be trimmed or moved, but not
extended past what the render kept. longform.mp4 itself is never changed.
"""

import argparse
import json
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET

FPS = 30            # render.py always writes 1920x1080, 30 fps, 48 kHz stereo
WIDTH, HEIGHT, AUDIO_RATE = 1920, 1080, 48000


def _add(parent, tag, text=None, **attributes):
    node = ET.SubElement(parent, tag, attributes)
    if text is not None:
        node.text = str(text)
    return node


def _rate(parent):
    rate = _add(parent, "rate")
    _add(rate, "timebase", FPS)
    _add(rate, "ntsc", "FALSE")


def _file(clip, video, frames):
    """Full file description in the first clip; later clips only refer to its id."""
    node = _add(clip, "file", id="longform")
    _add(node, "name", video.name)
    _add(node, "pathurl", "file://localhost/" + quote(video.resolve().as_posix().lstrip("/")))
    _rate(node)
    _add(node, "duration", frames)
    media = _add(node, "media")
    picture = _add(_add(media, "video"), "samplecharacteristics")
    _rate(picture)
    _add(picture, "width", WIDTH)
    _add(picture, "height", HEIGHT)
    audio = _add(media, "audio")
    sound = _add(audio, "samplecharacteristics")
    _add(sound, "depth", 16)
    _add(sound, "samplerate", AUDIO_RATE)
    _add(audio, "channelcount", 2)


def chapter_cuts(chapters, duration):
    """[(title, first frame, end frame)]: whole frames, no gap, no overlap, up to the last frame."""
    total = int(duration * FPS + 1e-6)
    starts = [0] + [round(chapter["start"] * FPS) for chapter in chapters[1:]]
    ends = starts[1:] + [total]
    cuts = [(" ".join(str(c["title"]).split()), a, b) for c, a, b in zip(chapters, starts, ends)]
    if not cuts or any(b <= a for _, a, b in cuts):
        raise ValueError("chapters do not give a forward timeline")
    return cuts


def build_xml(video, title, chapters, duration):
    video = Path(video)
    cuts = chapter_cuts(chapters, duration)
    total = cuts[-1][2]
    root = ET.Element("xmeml", version="4")
    sequence = _add(root, "sequence", id="longform-sequence")
    _add(sequence, "name", title or video.stem)
    _add(sequence, "duration", total)
    _rate(sequence)
    media = _add(sequence, "media")
    picture = _add(media, "video")
    look = _add(_add(picture, "format"), "samplecharacteristics")
    _rate(look)
    _add(look, "width", WIDTH)
    _add(look, "height", HEIGHT)
    _add(look, "pixelaspectratio", "square")
    _add(look, "fielddominance", "none")
    sound = _add(media, "audio")
    _add(sound, "numOutputChannels", 2)
    heard = _add(_add(sound, "format"), "samplecharacteristics")
    _add(heard, "depth", 16)
    _add(heard, "samplerate", AUDIO_RATE)
    tracks = [("v", "video", 1, _add(picture, "track")),
              ("l", "audio", 1, _add(sound, "track")), ("r", "audio", 2, _add(sound, "track"))]
    described = False
    for key, kind, channel, track in tracks:
        for index, (name, start, end) in enumerate(cuts):
            clip = _add(track, "clipitem", id=f"{key}{index:02d}")
            _add(clip, "name", name)
            _add(clip, "enabled", "TRUE")
            _add(clip, "duration", total)
            _rate(clip)
            for tag, frame in (("start", start), ("end", end), ("in", start), ("out", end)):
                _add(clip, tag, frame)
            if described:
                _add(clip, "file", id="longform")
            else:
                _file(clip, video, total)
                described = True
            source = _add(clip, "sourcetrack")
            _add(source, "mediatype", kind)
            _add(source, "trackindex", channel)
            for position, (other, other_kind, _, _) in enumerate(tracks):
                link = _add(clip, "link")   # picture and both sound channels move together
                _add(link, "linkclipref", f"{other}{index:02d}")
                _add(link, "mediatype", other_kind)
                _add(link, "trackindex", max(position, 1))
                _add(link, "clipindex", index + 1)
    for name, start, _ in cuts:
        marker = _add(sequence, "marker")
        _add(marker, "name", name)
        _add(marker, "comment", "")
        _add(marker, "in", start)
        _add(marker, "out", -1)
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + ET.tostring(root, encoding="unicode") + "\n"


def write_handoff(edit_dir):
    """Writes <edit_dir>/premiere.xml from render.json. Returns its path."""
    edit_dir = Path(edit_dir)
    video = edit_dir / "longform.mp4"
    if not video.is_file():
        raise FileNotFoundError(video)
    made = json.loads((edit_dir / "render.json").read_text(encoding="utf-8"))
    path = edit_dir / "premiere.xml"
    path.write_text(build_xml(video, made.get("title"), made["chapters"], made["duration"]), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("edit_dir", help="folder with longform.mp4 and render.json")
    print(write_handoff(parser.parse_args().edit_dir))
