# Cricket pipeline tests

Run the current suite from the repository root:

```powershell
.venv\Scripts\python.exe -m pytest tests/ -v --ignore=tests/test_face_detect.py
.venv\Scripts\python.exe dry_run.py https://youtu.be/test --skip-download --skip-transcribe
```

Fake failures go to `logs/tests.log`, never to `logs/pipeline.log`.

## Which tests are expensive (measured 2026-12-13 on this PC)

| What | Command | Time | Run it |
|---|---|---|---|
| One test file | `pytest tests/<file>.py -q` | 1-50 s | while editing |
| Fast tests, 1486 | `pytest tests/ -q --ignore=tests/test_face_detect.py -m "not slow"` | 29 s | after a step |
| Slow tests, 43 | the same with `-m slow` | about 93 s | with the full suite |
| Full suite, 1529 | the same without `-m` | 125-140 s | once, before a commit |
| Dry run | `dry_run.py https://youtu.be/test --skip-download --skip-transcribe` | 2 s | once, before a commit |
| LLM eval (Qwen4) | `tools/eval_edit_plan.py --planner llm` | 16 min (42 calls) | only after a change to the edit-plan prompt, rules or model |
| Real run, no upload | `-m automation.cli "<url>" --skip-download --source-scoped --skip-instagram` | 15 min 38 s when the long-form edit exists, 20 min 12 s when it must be made (long-form 9 min 40 s; its render is 40 s faster since, the full run was not timed again) | only when the owner says yes |

Put `.venv\Scripts\python.exe` in front (`-m pytest` for the tests). The first four need no GPU, network or LLM. The LLM eval and
the real run need Qwen4; loading it takes about 17 s.

After a change to the rules only (not the prompt), score the recorded answers again: `tools/eval_edit_plan.py --replay <run folder>`
takes seconds and needs no model. It stops when the prompt has changed. `--baseline <run folder>` compares with an older run; a
difference under 0.3 is noise (the same prompt gave 1.02 and 0.83). A run where the model failed says INVALID and ends with exit code 1.

A test that took 1 s or more has `@pytest.mark.slow`. They draw real covers, captions or video with Chromium and ffmpeg, or wait
for a timeout. Slowest files:

| File | Seconds | Run it after a change to |
|---|---|---|
| `automation/test_thumbs_engine.py` | 49 | cover templates, cutout, cover engine |
| `automation/test_ranker.py` | 11 | cover ranking, weights |
| `test_dry_run_safety.py` | 8 | `dry_run.py`, `automation/dryrun/` |
| `test_stadium_pipeline.py` | 6 | stadium layout |
| `test_stock_gameplay.py` | 6 | stock gameplay |
| `test_cricket_gameplay.py` | 4 | gameplay layout |
| `automation/test_broll_cards.py` | 4 | B-roll cards |
| `automation/test_marker_caption.py` | 4 | captions |

Mark a new test that takes 1 s or more. List the times again with `--durations=45`.

## Cleanup (completed 2026-11-03)

- Removed the permanently skipped `test_pipeline_overhaul.py`. Its duplicate
  provider, SEO, transcription, upload and legacy face-detection checks belong
  to the dedicated active suites. The still-useful structured phase-logging and
  config-validation checks now run in `test_logger.py` and
  `test_dry_run_fixtures.py`.
- Removed obsolete assertions forbidding the supported native DeepSeek provider,
  fixed provider/model totals, the duplicate Mimo catalog check, and duplicate
  circuit-breaker/token-bucket checks. Current credential-aware routing,
  per-model token buckets, cooldowns, auth/quota errors and restricted SEO
  fallback remain covered.
- Removed the hardware-specific “software must beat DXVA2” timing assertion.
  It ignored command exit status and cannot establish correctness across PCs.
  Functional NV12 conversion/frame-sampling tests remain.
- Removed the deleted tests' entries from the shared expected-failure registry;
  no collection exclusions or replacement skip lists were added.
- Reactivated the Instagram caption/SEO suite. Removed its module-wide skip,
  fake `sys.modules` evidence module and global minimal-config replacement.
  Tests now stub the real call boundaries without affecting other suites.
- Removed the obsolete “lazy AI client not implemented yet” skip branch.

## Known gaps are not obsolete tests

Two existing NV12/frame-sampling checks remain in the shared baseline
expected-failure registry. Their functionality is still relevant; cleanup
does not repair or certify that behavior.

Two previously blanket-skipped Instagram checks now execute as **strict**
expected failures with concrete reasons:

- Hook-length enforcement is bypassed despite the prompt's 55-character rule.
- Supplied hashtags bypass evidence allowlisting in `_validate_and_scrub`.

These are existing implementation gaps, not permission to weaken those safety
requirements. A future fix must make the checks pass and remove the markers;
an unexpected pass already fails the suite. No production policy was changed
to make this cleanup pass.

Keep current release-review, delivery-QC, caption-fidelity, source-boundary,
owned-channel learning, ingestion/resource-safety and remote-side-effect tests.
A test is not disposable just because it fails or requires an optional tool.

Cleanup inventory and validation logs:
`reports/test-suite-cleanup-20261102/` (work started before midnight).

Validation: **1,111 passed, 0 skipped, 4 expected failures**; required pipeline
dry run PASS; `git diff --check` PASS. The previous suite reported 1,083 passed,
47 skipped and 18 expected failures. That comparison reflects deletion,
consolidation and restored execution, not new production functionality.
Production file identities and all 459 preserved media/evidence files are unchanged.
