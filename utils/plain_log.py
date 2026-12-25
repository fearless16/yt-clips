"""Log messages in plain words, for the screen only. `logs/pipeline.log` keeps every original line.

`plain(level, text)` gives the line to show, or None for a line that helps nobody who watches a run. A warning or an
error is never hidden, and a message without a rule here is shown as it is.
"""

import logging
import re

# Shown only with --verbose: the inner talk of yt-dlp, ffmpeg, the face detector and the model server.
_NOISE = re.compile(
    r"^(\[(youtube|info|hlsnative|Merger|ExtractAudio|download|dashsegments|FixupM3u8|#\w+)\b|ERROR: \[|Destination:"
    r"|Deleting original file|LLM JSON:|Loaded token|Encoded face from|Encoding \d+ reference|Successfully (loaded|downloaded)"
    r"|SCRFD |GPU vendor|Testing encoder|Using encoder|Instagram fan-out held|aria2c downloader|Shorts validation passed"
    r"|ASR wrote |\[shorts_intelligence\] recorded|\[clip_?\d+\] (Found dynamic|Variable speed|Analyzing)"
    r"|Pre-filter: (?P<all>\d+)/(?P=all) clips passed|100% of |Extracted \d+ RMS)")
_PROGRESS = re.compile(r"^([\d.]+)% of ~?\s*([\d.]+)(\w+) at\s+([\d.]+)(\w+)/s ETA (\S+)(?: \(frag (\d+)/)?")
_BAR = 24

_EDITOR = {"discovery": "AI is reading the stream for good moments (this can take some minutes)",
           "boundary_review": "AI is setting the exact start and end of each moment",
           "final_review": "AI is choosing the best moments"}


def clock(stamp):
    """00:06:37 -> 6:37, 01:03:09 -> 1:03:09."""
    return re.sub(r"^0(?=\d:)", "", re.sub(r"^00:", "", stamp))


def _seconds_of(stamp):
    total = 0
    for part in stamp.split(":"):
        total = total * 60 + int(part)
    return total


def _names(match):
    applied, rejected, failed, chunks = map(int, match.groups())
    text = f"{applied} names corrected in the transcript"
    return text + (f", but {failed} of {chunks} parts could not be checked" if failed else "")


def _editor(match):
    words = _EDITOR.get(match[1], f"AI is working on the selection ({match[1].replace('_', ' ')})")
    return words + (", next part" if match[1] == "discovery" and int(match[2] or 1) > 1 else "")


def _cover_reason(text):
    return re.sub(r"(?s)^(\w+Error: |\w+Failed: )?no frame has a clean host layout.*",
                  "In no frame the host stands clear of the chat and the graphics", text)


def _delivered(match):
    cover, url = match.groups()
    return f"Done: {url}  " + ("(our cover is on it)" if cover == "VERIFIED" else "(WITHOUT our cover, YouTube shows a frame of its own)")


def _seo(match):
    how, clip = match.groups()
    return f"{clip}: title and description written" if how == "llm" else (
        f"{clip}: only a simple standard title, because the AI gave no usable answer. Please check it")


_RULES = [(re.compile(pattern), words) for pattern, words in (
    (r"^Video Title: (.*)", r"Video: \1"),
    (r"^Attempting download with yt-dlp client set: (\S+).*", r"Asking YouTube for the video (as \1)"),
    (r"(?s)^yt-dlp failed for (\S+).*?ERROR: \[youtube\] \S+: ([^\n.]+).*", r"Download as \1 did not work: \2"),
    (r"^Download complete → (.*?) \((.*)\)$", r"Saved: \1 (\2)"),
    (r"^Transcript name fix: (\d+) applied, (\d+) rejected, (\d+)/(\d+) chunks failed.*", _names),
    (r"^Extracting audio for RMS analysis.*", "Listening for the loud moments"),
    (r"^Discovery: .*?(\d+) ranked candidates.*", r"\1 possible moments found"),
    (r"^Editorial (\w+): .*?(?:, call (\d+))?$", _editor),
    (r"^Flash roman repaired: .*source='([^']*)'.*", r"One caption word was written again ('\1')"),
    (r"(?s)^Custom cover unusable for (\S+?)\.mp4.*", r"\1: there is no cover that can be sent to YouTube"),
    (r"^Local LLM unloaded so that Whisper.*", "Speech recognition is listening to the chosen moments"),
    (r"^Local LLM ready: .* serves (.*)", r"The local AI is ready (\1)"),
    (r"^Local LLM stopped.*", "The local AI is stopped, its memory is free again"),
    (r"^llama-swap is not answering; starting it.*", "The local AI was not running, starting it"),
    (r"^(\w+): (\d\d:\d\d:\d\d) -> (\d\d:\d\d:\d\d) \(score=([\d.]+)\)", lambda m: (
        f"{m[1]} picked: {clock(m[2])} to {clock(m[3])} ({_seconds_of(m[3]) - _seconds_of(m[2])} s), score {float(m[4]):.0f}")),
    (r"^Highlights saved -> .*\((\d+) clips, (\d+) reserves\)", r"\1 picked, \2 in reserve"),
    (r"^Starting parallel export with (\d+) workers", r"Making up to \1 clips at the same time"),
    (r"^\[\d+/\d+\] Exported: (\S+)", r"\1: video ready"),
    (r"^Waiting for (\d+) SEO tasks.*", r"AI is writing titles and descriptions (\1)"),
    (r"^SEO done \((\w+)\): (\S+)", _seo),
    (r"^Export complete: (\d+) clips in (.*)", r"\1 Shorts saved in \2"),
    (r"^\[(\S+)\] Generating cover", r"\1: drawing the cover"),
    (r"^Cover of (\w+)\.mp4 comes from the search '(.*?)'.*", r"\1: no easy frame for the cover, found one with a wider search (\2)"),
    (r"(?s)^(?:Thumbnail generation failed for|\[stage7b\]) (\S+?)\.mp4: (.*)", lambda m: f"{m[1]}: no cover. {_cover_reason(m[2])}"),
    (r"^Schedule generated for (\d+) clips", r"Publish times are set (\1)"),
    (r"^Uploading to YouTube: (.*)", r"Uploading: \1"),
    (r"^Video received by YouTube: (\S+);.*", r"YouTube has the video (\1). It stays private until our cover is on it"),
    (r"^YouTube delivery complete \(thumbnail (\w+)\): (\S+)", _delivered),
    (r"^\[shorts_intelligence\] (.*)", r"\1"),
    (r"^\[(clip_?\d+|reserve_?\d+)\] (.*)", r"\1: \2"),
)]


def progress(text):
    """(percent, line) of a yt-dlp progress message, else None."""
    match = _PROGRESS.match(text)
    if not match:
        return None
    percent = 0.0 if match[7] == "0" else float(match[1])          # the first report of a stream has no real size yet
    full = round(_BAR * percent / 100)
    left = "" if match[6] == "Unknown" or percent == 100 else f"  {clock('00:' + match[6]) if match[6].count(':') == 1 else match[6]} left"
    unit = lambda value: value.replace("iB", "B")
    return percent, (f"{'━' * full}{'─' * (_BAR - full)} {percent:3.0f}%  of {match[2]} {unit(match[3])}"
                     f"  {float(match[4]):.0f} {unit(match[5])}/s{left}")


def plain(level, text):
    text = text.strip()
    if level < logging.WARNING and _NOISE.match(text):
        return None
    for pattern, words in _RULES:
        match = pattern.match(text)
        if match:
            return words(match) if callable(words) else match.expand(words)
    return text


# ── the results of a stage and of a run ─────────────────────────────────────

STEPS = {
    "drive_pull": "Get the files from Drive", "download": "Download the stream", "transcribe": "Read what was said",
    "highlight": "Pick the best moments", "export": "Make the Shorts", "thumbnails": "Draw the covers",
    "sync": "Copy to Drive", "upload": "Upload to YouTube",
}
_SOURCES = {"youtube_api": "YouTube captions", "whisper": "speech recognition"}
_COUNTS = {
    "candidates": "moments found", "selected": "picked", "rejected": "rejected",
    "exported": "Shorts made", "seo_generated": "titles written", "generated": "covers drawn",
    "preserved": "covers kept", "uploaded": "uploaded", "failures": "problems", "segments": "lines of speech",
    "existing": "Shorts already there", "skipped_no_meta": "without a title",
}
_ONE = {"moments": "moment", "Shorts": "Short", "titles": "title", "covers": "cover", "problems": "problem", "lines": "line"}
_HIDDEN = {"video_path", "review_candidates"}          # said on a line above, or a number for the log only
_ZERO_SAYS_NOTHING = {"rejected", "preserved", "failures", "skipped_no_meta"}
_SKIPPED = {"sync not requested or explicitly skipped": "not asked for"}


def source_name(source):
    source = str(source)
    kind = source.split(":")[-1]
    return _SOURCES.get(kind, kind.replace("_", " ")) + (" (saved from before)" if source.startswith("cached") else "")


def count(number, words):
    first, _, rest = words.partition(" ")
    return f"{number} {_ONE.get(first, first) if number == 1 else first}{' ' + rest if rest else ''}"


def stage_details(metadata):
    """The result of a stage as short phrases: `exported=2` -> `2 Shorts made`."""
    phrases = []
    for key, value in metadata.items():
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            continue
        if key in _HIDDEN or (key == "reason" and metadata.get("failures")):
            continue
        if key in _COUNTS:
            if value or key not in _ZERO_SAYS_NOTHING:
                phrases.append(count(value, _COUNTS[key]))
        elif key == "source":
            phrases.append(f"from {source_name(value)}")
        elif key in ("reason", "directory"):
            phrases.append(_SKIPPED.get(str(value), str(value)))
        else:
            phrases.append(f"{key.replace('_', ' ')}: {value}")
    return phrases


_FAILURES = [(re.compile(pattern), words) for pattern, words in (
    (r"(?s)^stage7b:? (\S+?)\.mp4: (.*)", lambda m: f"{m[1]}: no cover could be drawn. {_cover_reason(m[2])}"),
    (r"(?s)^delivery_qc (\S+?)\.mp4: (.*)", r"\1: did not pass the picture and sound check, so it is left out. \2"),
    (r"^editorial_target: 0 of (\d+) drafts exported.*", r"None of the \1 picked moments became a Short"),
    (r"(?s)^seo_retry: (.*)", r"Writing the titles again did not work: \1"),
    (r"(?s)^stage\d\w*:? (?:(\S+?)\.mp4: )?(.*)", lambda m: f"{m[1]}: {m[2]}" if m[1] else m[2]),
)]


def failure(text):
    for pattern, words in _FAILURES:
        match = pattern.match(str(text))
        if match:
            return words(match) if callable(words) else match.expand(words)
    return str(text)
