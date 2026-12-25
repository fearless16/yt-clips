# Pipeline console and logs

Run normally with `run_pipeline.bat` or `.venv\Scripts\python.exe -m automation.cli URL`.

The screen reads from top to bottom:

1. A yellow box with the link, the mode (upload or local only) and the run number.
2. One block per step, numbered. Its messages stand on a rail: time, a sign when something is wrong, plain words.
3. A summary box: what became of the moments, **one line per Short** (title, length, cover, where it is now, link), the
   problems, the time of each step, and where the files are. "✗ no cover" in red means YouTube has no cover of ours.

- **Green ✓**: that step, or the whole job, completed.
- **Amber !**: partly completed, or a review is needed.
- **Red ✗**: failed work.
- **Grey ○**: skipped. A run without a result has no tick.

Local draft completion is **not release approval**. A requested upload that YouTube did not confirm never gets an overall tick.

## The words on the screen

`utils/plain_log.py` holds them: `_RULES` turns a log message into a plain sentence, `_NOISE` hides the inner talk of yt-dlp,
ffmpeg and the model server, `STEPS` names the steps, `_FAILURES` words the problems. A message without a rule is shown as it
is. Warnings and errors are never hidden (only the same one twice in a row is shown once). A download shows four progress lines.
`utils/pipeline_display.py` draws the look. The rows of the summary come from the files beside each clip
(`automation/stages/finish.py`, `clip_rows`).

## Diagnostics

- `--verbose`: every original message with its module, DEBUG included.
- `--json-logs`: JSON events instead of the view.
- `logging.level` and `logging.console_format` in `config.yaml` set the defaults.
- `logs/pipeline.log` always keeps every original message as JSON lines, with DEBUG records and tracebacks.
- `run_id` ties the events of one run together; `stage`, `status`, `duration_ms` and `metadata` describe a step.

There is no refreshing animation and no guessed percentage. `NO_COLOR=1` turns the colours off, in the launcher too.
Times of parallel work overlap; they are not added up.
