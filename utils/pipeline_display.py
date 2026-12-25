"""The terminal view of a run: static lines, no refresh loops, no hidden errors, no fake progress.

It reads top to bottom: a header, then every step with its messages on a rail, then a summary that says for every
Short what became of it, what went wrong and what to do next. The words come from `utils/plain_log.py`. With --verbose
the original messages are shown, with their module.
"""

import logging
import os
import re
from datetime import datetime

from rich import box
from rich.console import Group
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from utils import plain_log

_ACCENT = "#5b9dff"
_GOLD = "#ffc83d"
_DIM = "bright_black"
_BAR = 24
_MODES = {"YOUTUBE UPLOAD REQUESTED": "With YouTube upload", "LOCAL": "Local only, nothing is uploaded",
          "LOCAL DRAFT": "Local only, nothing is uploaded"}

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
_LEVELS = ((logging.ERROR, "✗", "bright_red"), (logging.WARNING, "!", "yellow"))
# One colour per clip, so parallel exports can be followed by eye.
_CLIP_COLOURS = ("#5b9dff", "#ffc83d", "#4fd6be", "#ff9e64", "#9ece6a", "#89ddff")

_STAGE = re.compile(r"^stage\s+\S+\s+(.*)$")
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


def _step_name(stage, phase):
    match = _STAGE.match(str(phase))
    return plain_log.STEPS.get(stage) or (match[1] if match else str(phase or stage))


def _message(text, style=None):
    text = Text(_short(_EMOJI.sub("", text)).strip(), overflow="fold")
    text.highlight_regex(r"https?://\S+", f"underline {_ACCENT}")
    text.highlight_regex(r"━+", _ACCENT)
    text.highlight_regex(r"─+|->|→", _DIM)
    for match in _CLIP.finditer(text.plain):
        colour = _CLIP_COLOURS[(int(match[1]) - 1) % len(_CLIP_COLOURS)]
        text.stylize(f"bold {colour}", *match.span())
    if style:
        text.stylize_before(style)
    return text


def _log_line(record, text, module=""):
    icon, style = next(((icon, style) for floor, icon, style in _LEVELS if record.levelno >= floor), (" ", None))
    row = Table.grid(padding=(0, 1))
    for width in (1, 5, 1):
        row.add_column(width=width, style=_DIM)
    cells = ["│", datetime.fromtimestamp(record.created).strftime("%H:%M"), Text(icon, style=f"bold {style}" if style else "")]
    if module:
        row.add_column(width=14, no_wrap=True, style=_DIM)
        cells.append(module.rsplit(".", 1)[-1][:14])
    row.add_column(overflow="fold")
    row.add_row(*cells, _message(text, style))
    return row


def _stage_line(record, number, verbose):
    status = record.status
    icon, label, style = _state(status)
    name = _step_name(record.stage, getattr(record, "phase", ""))
    if status == "start":
        line = Text("\n")
        line.append(f" {number} ", style=f"bold black on {_ACCENT}")
        line.append(f" {name}", style="bold")
        return line
    metadata = getattr(record, "metadata", None) or {}
    details = [_short(phrase) for phrase in ([f"{key}={value}" for key, value in metadata.items()] if verbose
                                             else plain_log.stage_details(metadata))]
    if status == "skipped":
        return Text(f"\n {icon}  {name}: {label}" + "".join(f" · {phrase}" for phrase in details), style=_DIM)
    line = Text("╰ ", style=_DIM)
    line.append(f"{icon} {label}", style=f"bold {style}")
    line.append(f"  {_seconds(getattr(record, 'duration_ms', 0))}", style=_GOLD)
    if details:
        line.append("  " + " · ".join(details), style="default")
    if record.exc_info and record.exc_info[1]:
        error = record.exc_info[1]
        line.append(f"\n  {type(error).__name__}: {error}", style="bright_red")
    return line


def _panel(content, title, style):
    return Panel(content, title=title, title_align="left", border_style=style, box=box.ROUNDED, padding=(0, 2))


def _header(record, meta):
    lines = Text(str(meta.get("source", "")), style="bold")
    mode = str(meta.get("mode", "LOCAL"))
    lines.append(f"\n{_MODES.get(mode, mode)}", style=_DIM)
    lines.append(f"  ·  run {getattr(record, 'run_id', None) or 'unknown'}", style=_DIM)
    return _panel(lines, Text(" YT CLIPS ", style=f"bold black on {_GOLD}"), _GOLD)


def _timings(stages):
    """Real share of the run per stage; a stage that ran always shows at least one block."""
    total = sum(stage["duration_ms"] for stage in stages) or 1
    table = Table.grid(padding=(0, 2))
    for justify in ("left", "left", "right", "left"):
        table.add_column(justify=justify, no_wrap=True)
    for stage in stages:
        if stage["status"] == "skipped":
            continue
        icon, label, style = _state(stage["status"])
        blocks = round(_BAR * stage["duration_ms"] / total)
        if stage["duration_ms"] and not blocks:
            blocks = 1
        bar = Text("━" * blocks, style=style)
        table.add_row(Text(f"{icon} {label}", style=style), Text(_step_name(stage.get("stage"), stage["phase"])),
                      Text(_seconds(stage["duration_ms"]), style=_GOLD), bar)
    return table


def _list(icon, style, lines):
    table = Table.grid(padding=(0, 1))
    table.add_column(style=f"bold {style}")
    table.add_column(overflow="fold")
    for line in lines:
        table.add_row(icon, line)
    return table


def _heading(words):
    return Text(f"\n{words}", style=f"bold {_GOLD}")


def _clips(clips):
    """One line per Short: name, title, length, cover, where it is now."""
    table = Table.grid(padding=(0, 2))
    for justify, extra in (("left", {"no_wrap": True}), ("left", {"max_width": 44}), ("right", {"no_wrap": True}),
                           ("left", {"no_wrap": True}), ("left", {"overflow": "fold"})):
        table.add_column(justify=justify, **extra)
    for clip in clips:
        good = clip["cover"]
        where = Text(clip["where"], style="bright_green" if clip.get("url") and good else "yellow" if clip.get("url") else "")
        if clip.get("url"):
            where.append(f"\n{clip['url']}", style=f"underline {_ACCENT}")
        length = clip.get("seconds")
        table.add_row(_message(clip["id"]), Text(clip["title"] or "(no title)", overflow="fold"),
                      Text(f"{length:.0f} s" if length else "", style=_DIM),
                      Text("✓ cover" if good else "✗ no cover", style="bright_green" if good else "bold bright_red"), where)
    return table


def _summary(record, meta):
    status = getattr(record, "status", "unknown")
    icon, label, style = _state(status)
    title = {"ok": "JOB COMPLETE", "empty": "NO OUTPUT", "review": "REVIEW REQUIRED"}.get(status, f"JOB {label}")
    heading = Text(f" {icon} {title} ", style=f"bold {style}")
    heading.append(f" {_seconds(getattr(record, 'duration_ms', 0))} ", style=_GOLD)

    funnel = Text()
    for index, (key, name) in enumerate((("candidates", "moments found"), ("selected", "picked"),
                                         ("exported", "Shorts made"), ("uploaded", "uploaded"))):
        funnel.append(" → " if index else "", style=_DIM)
        number, _, words = plain_log.count(meta.get(key, 0), name).partition(" ")
        funnel.append(number, style="bold")
        funnel.append(f" {words}", style=_DIM)
    content = [funnel]
    if meta.get("clips"):
        content += [_heading("SHORTS"), _clips(meta["clips"])]
    failures = list(dict.fromkeys(plain_log.failure(text) for text in meta.get("failures", [])))
    if failures:
        content += [_heading("PROBLEMS"), _list("✗", "bright_red", [_message(text) for text in failures])]
    notes = []
    if meta.get("upload_requested") and meta.get("uploaded", 0) < meta.get("exported", 0):
        notes.append("Upload was requested, but not every Short is confirmed on YouTube.")
    if meta.get("review_required") and meta.get("exported") and not meta.get("uploaded"):
        notes.append("Watch the Shorts before you upload them. A finished run is not release approval; the review is still needed.")
    elif meta.get("exported") and not meta.get("uploaded"):
        notes.append("Nothing was uploaded. The Shorts are only on this computer; this is not release approval.")
    if notes:
        content += [Text(""), _list("!", "yellow", [Text(note, style="yellow") for note in notes])]
    if meta.get("stages"):
        content += [_heading("TIME"), _timings(meta["stages"])]
    files = Table.grid(padding=(0, 2))
    files.add_column(style=_DIM, no_wrap=True)
    files.add_column(overflow="fold")
    for directory in meta.get("output_dirs", []):
        files.add_row("Shorts", Text(_short(directory), style=f"bold {_ACCENT}"))
    files.add_row("Full log", Text(f"{meta.get('log_file', 'logs/pipeline.log')}  (run {getattr(record, 'run_id', None) or 'unknown'})"))
    content += [_heading("FILES"), files]
    return Group(Text(""), _panel(Group(*content), heading, style))


class _Screen:
    """What the whole screen has shown so far. Every logger has its own handler, so this is shared."""
    step = 0
    progress = 0
    warning = None


class PipelineConsoleHandler(RichHandler):
    """Style structured events; leave the JSON records and message text intact."""

    def __init__(self, *args, verbose=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.verbose = verbose

    def emit(self, record):
        try:
            text = self._words(record)
        except (TypeError, ValueError, KeyError, AttributeError, IndexError):
            text = record.getMessage()                 # a rule that fails must not swallow the message
        if text is None:
            return
        record.screen_text = text
        super().emit(record)

    def _words(self, record):
        """The words for the screen, or None for a line nobody needs to see."""
        text = record.getMessage()
        if self.verbose or getattr(record, "stage", None):
            return text
        text = _EMOJI.sub("", text).strip()
        report = plain_log.progress(text)
        if report:                                     # four lines of a download are enough
            percent, line = report
            quarter = int(percent // 25)
            if percent < 5:                            # the next file (the sound comes after the picture)
                _Screen.progress = 0
            if quarter <= _Screen.progress:
                return None
            _Screen.progress = quarter
            return line
        text = plain_log.plain(record.levelno, text)
        if record.levelno >= logging.WARNING:          # the module and the stage often report the same problem
            if text == _Screen.warning:
                return None
            _Screen.warning = text
        return text

    def render_message(self, record: logging.LogRecord, message: str):
        try:
            return self._render_event(record)
        except (TypeError, ValueError, KeyError, AttributeError):
            # A malformed optional display field must never stop the job or
            # drop its original diagnostic. JSON still receives the record.
            return Text(record.getMessage())

    def render(self, *, record, traceback, message_renderable):
        # The line carries its own time.
        return message_renderable

    def _render_event(self, record):
        stage = getattr(record, "stage", None)
        status = getattr(record, "status", None)
        if stage == "pipeline":
            meta = getattr(record, "metadata", None) or {}
            if status == "start":
                _Screen.step, _Screen.progress, _Screen.warning = 0, 0, None
                return _header(record, meta)
            return _summary(record, meta)
        if stage and status:
            if status == "start":
                _Screen.step += 1
                _Screen.progress = 0
            return _stage_line(record, _Screen.step, self.verbose)
        return _log_line(record, record.screen_text, record.name if self.verbose else "")
