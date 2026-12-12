"""Static Rich telemetry: no refresh loops, hidden errors, or fake progress.

One run reads top to bottom as a tree: a header, then every stage as a branch with its log
lines on a rail (time, module, message), then a summary with the real time of each stage.
"""

import logging
import os
import re
from datetime import datetime

from rich.console import Group
from rich.logging import RichHandler
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

_ACCENT = "#5b9dff"
_GOLD = "#ffc83d"
_DIM = "bright_black"
_BAR = 24

_STATES = {
    "start": ("▶", "RUNNING", _ACCENT),
    "ok": ("✓", "COMPLETE", "bright_green"),
    "failed": ("✗", "FAILED", "bright_red"),
    "partial": ("!", "PARTIAL", "yellow"),
    "review": ("!", "REVIEW", "yellow"),
    "empty": ("–", "NO OUTPUT", "yellow"),
    "skipped": ("○", "SKIPPED", _DIM),
    "cancelled": ("!", "CANCELLED", "yellow"),
}
_LEVELS = ((logging.ERROR, "error", "bright_red"), (logging.WARNING, "warn", "yellow"))
# One colour per clip, so parallel exports can be followed by eye.
_CLIP_COLOURS = ("#5b9dff", "#ffc83d", "#4fd6be", "#ff9e64", "#9ece6a", "#89ddff")

_STAGE = re.compile(r"^stage\s+(\S+)\s+(.*)$")
_CLIP = re.compile(r"\b(?:clip|reserve)(\d+)\b")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿️]\\s*")


def _state(status):
    # Unknown states must not inherit a successful visual treatment.
    return _STATES.get(status, ("?", "UNKNOWN", "yellow"))


def _seconds(ms):
    seconds = ms / 1000
    return f"{seconds:.1f}s" if seconds < 60 else f"{int(seconds // 60)}m {int(seconds % 60):02d}s"


def _short(value):
    """Paths inside the project are shown relative to it."""
    return str(value).replace(os.getcwd() + os.sep, "")


def _stage_name(phase):
    match = _STAGE.match(str(phase))
    return match.groups() if match else ("", str(phase))


def _message(record):
    text = Text(_short(_EMOJI.sub("", record.getMessage())).strip(), overflow="fold")
    text.highlight_regex(r"\b\d+(?:\.\d+)?(?:s|ms|x|%|dB)?(?![\w.])", "#89ddff")
    text.highlight_regex(r"\b\w+(?==)", _DIM)
    text.highlight_regex(r"->|→", _DIM)
    for match in _CLIP.finditer(text.plain):
        colour = _CLIP_COLOURS[(int(match[1]) - 1) % len(_CLIP_COLOURS)]
        text.stylize(f"bold {colour}", *match.span())
    for level, _, style in _LEVELS:
        if record.levelno >= level:
            text.stylize_before(style)
            break
    return text


def _log_line(record):
    level, style = next(((name, style) for floor, name, style in _LEVELS if record.levelno >= floor),
                        (record.name.rsplit(".", 1)[-1][:14], _DIM))
    row = Table.grid(padding=(0, 1))
    row.add_column(width=1, style=_DIM)
    row.add_column(width=8, style=_DIM)
    row.add_column(width=14, no_wrap=True)
    row.add_column(overflow="fold")
    row.add_row("│", datetime.fromtimestamp(record.created).strftime("%H:%M:%S"),
                Text(level, style=style), _message(record))
    return row


def _stage_line(record):
    status = record.status
    icon, label, style = _state(status)
    number, name = _stage_name(getattr(record, "phase", record.stage))
    if status == "start":
        line = Text(f"\n{icon} ", style=f"bold {style}")
        line.append(name, style="bold")
        line.append(f"  stage {number}" if number else "", style=_DIM)
        return line
    line = Text("" if status == "skipped" else "╰ ", style=_DIM)
    line.append(f"{icon} {label}", style=f"bold {style}")
    line.append(f"  {name}", style=_DIM if status == "skipped" else "bold")
    if status != "skipped":
        line.append(f"  {_seconds(getattr(record, 'duration_ms', 0))}", style=_GOLD)
    metadata = getattr(record, "metadata", None) or {}
    details = [_short(value) if key == "reason" else f"{key}={_short(value)}"
               for key, value in metadata.items()
               if isinstance(value, (int, float, str)) and value is not None]
    if details:
        line.append("  " + " · ".join(details), style=_DIM)
    if record.exc_info and record.exc_info[1]:
        error = record.exc_info[1]
        line.append(f"\n  {type(error).__name__}: {error}", style="bright_red")
    return line


def _header(record, meta):
    title = Text("yt-clips", style=f"bold {_ACCENT}")
    title.append(f"  run {getattr(record, 'run_id', None) or 'unknown'}", style=_GOLD)
    title.append(f"  {meta.get('mode', 'LOCAL')}", style=_DIM)
    return Group(Rule(style=_DIM), title, Text(f"$ {meta.get('source', '')}"), Rule(style=_DIM))


def _timings(stages):
    """Real share of the run per stage; a stage that ran always shows at least one block."""
    total = sum(stage["duration_ms"] for stage in stages) or 1
    table = Table.grid(padding=(0, 2))
    for justify in ("left", "left", "right", "left"):
        table.add_column(justify=justify, no_wrap=True)
    for stage in stages:
        icon, label, style = _state(stage["status"])
        blocks = round(_BAR * stage["duration_ms"] / total)
        if stage["duration_ms"] and not blocks:
            blocks = 1
        bar = Text("━" * blocks, style=style)
        bar.append("━" * (_BAR - blocks), style="grey23")
        table.add_row(Text(f"{icon} {label}", style=style), Text(_stage_name(stage["phase"])[1]),
                      Text(_seconds(stage["duration_ms"]), style=_GOLD), bar)
    return table


def _summary(record, meta):
    status = getattr(record, "status", "unknown")
    icon, label, style = _state(status)
    title = {"ok": "JOB COMPLETE", "empty": "NO OUTPUT", "review": "REVIEW REQUIRED"}.get(status, f"JOB {label}")
    heading = Text(f"{icon} {title}", style=f"bold {style}")
    heading.append(f"  {_seconds(getattr(record, 'duration_ms', 0))}", style=_GOLD)
    heading.append(f"  run {getattr(record, 'run_id', None) or 'unknown'}", style=_DIM)

    funnel = Text()
    for index, (key, name) in enumerate((("candidates", "candidates"), ("selected", "selected"),
                                         ("exported", "exported"), ("uploaded", "uploaded"))):
        funnel.append(" → " if index else "", style=_DIM)
        funnel.append(str(meta.get(key, 0)), style="bold")
        funnel.append(f" {name}", style=_DIM)
    counts = Table.grid(padding=(0, 2))
    counts.add_column(style=_DIM, no_wrap=True)
    counts.add_column(overflow="fold")
    counts.add_row("funnel", funnel)
    counts.add_row("rejected", str(meta.get("rejected", 0)))
    counts.add_row("seo", str(meta.get("seo_generated", 0)))
    counts.add_row("covers", f"{meta.get('thumbnails_generated', 0)} new, {meta.get('thumbnails_preserved', 0)} preserved")
    counts.add_row("transcript", Text(str(meta.get("transcript_source", "none"))))
    counts.add_row("selection", Text(str(meta.get("selection_status", "NOT_RUN"))))
    for directory in meta.get("output_dirs", []):
        counts.add_row("output", Text(_short(directory), style=f"bold {_ACCENT}"))
    counts.add_row("log", Text(str(meta.get("log_file", "logs/pipeline.log"))))

    content = [Text(""), Rule(style=style), heading, Text("")]
    if meta.get("stages"):
        content += [_timings(meta["stages"]), Text("")]
    content.append(counts)
    if meta.get("upload_requested") and meta.get("uploaded", 0) < meta.get("exported", 0):
        content.append(Text("Upload requested, but not every export has a confirmed YouTube upload.", style="yellow"))
    if meta.get("review_required") and meta.get("exported"):
        content.append(Text("Draft completion is not release approval; owner review is still required.", style="yellow"))
    elif meta.get("exported") and not meta.get("uploaded"):
        content.append(Text("Local artifacts only. No YouTube upload performed; not release approval.", style=_DIM))
    for failure in meta.get("failures", []):
        content.append(Text(f"✗ {failure}", style="bright_red"))
    content.append(Rule(style=style))
    return Group(*content)


class PipelineConsoleHandler(RichHandler):
    """Style structured events; leave the JSON records and message text intact."""

    def render_message(self, record: logging.LogRecord, message: str):
        try:
            return self._render_event(record)
        except (TypeError, ValueError, KeyError, AttributeError):
            # A malformed optional display field must never stop the job or
            # drop its original diagnostic. JSON still receives the record.
            return Text(record.getMessage())

    def render(self, *, record, traceback, message_renderable):
        # The line carries its own time and module columns.
        return message_renderable

    def _render_event(self, record):
        stage = getattr(record, "stage", None)
        status = getattr(record, "status", None)
        if stage == "pipeline":
            meta = getattr(record, "metadata", None) or {}
            return _header(record, meta) if status == "start" else _summary(record, meta)
        if stage and status:
            return _stage_line(record)
        return _log_line(record)
