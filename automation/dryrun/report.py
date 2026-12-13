"""What the dry run prints."""

EXPECTED_PHASE_STAGES = [
    "transcript_fetch", "download", "transcribe", "highlight", "export",
    "seo", "thumbnails", "sync", "upload", "longform",
    "shorts_intelligence",
]


def list_external_calls() -> None:
    calls = [
        ("subprocess.run (ffmpeg/ffprobe/yt-dlp)", "media processing & download"),
        ("subprocess.Popen (yt-dlp via download.py)", "video download"),
        ("googleapiclient.discovery.build", "YouTube Data API + Drive API"),
        ("utils.ai_client.AIClient.*", "all AI providers (OpenCode, Groq, etc.)"),
        ("utils.whisper_cpp.run_whisper_cli", "local GPU transcription (whisper.cpp)"),
        ("youtube_transcript_api.YouTubeTranscriptApi", "YouTube transcript fetch"),
        ("PIL.Image / ImageDraw / ImageFont", "thumbnail compositing"),
        ("requests.Session", "HTTP trends (cricbuzz, google trends, etc.)"),
        ("openai.OpenAI chat.completions.create", "AI provider HTTP fallback"),
        ("upload._probe_video", "ffprobe video metadata"),
        ("google.oauth2.credentials.Credentials", "OAuth token loading/refresh"),
        ("scheduler.get_next_upload_time", "upload scheduling"),
    ]
    print("\nIntercepted External API Calls:")
    print("=" * 70)
    for name, desc in calls:
        print(f"  {name:<50s} {desc}")
    print()


def print_report(result: dict) -> bool:
    """Print the report; True when the whole dry run passed."""
    cfg_checks = result["config_checks"]
    cfg_ok = sum(1 for _, ok, _ in cfg_checks if ok)
    v = result["validation"]
    expected_stages = set(EXPECTED_PHASE_STAGES)
    logged = set(result["logged_stages"])

    print()
    print("=" * 70)
    print("DRY RUN COMPLETE — VALIDATION REPORT")
    print("=" * 70)
    print(f"  run_id:             {result['run_id']}")
    print(f"  Exported:           {len(result['exported'])} clips")
    print(f"  Uploaded:           {result['uploaded_count']}")
    print(f"  Selected clips:     {result.get('selected_clips', 0)}")
    print(f"  SEO generated:      {result.get('seo_generated', 0)}")
    print(f"  Failures:           {len(result['failures'])}")
    print(f"  Elapsed:            {result['total_seconds']:.2f}s")
    print(f"  Transcript source:  {result['transcript_source']}")
    print()
    print("  [1] Config tunables (overhaul):")
    for key, ok, val in cfg_checks:
        mark = "PASS" if ok else "FAIL"
        print(f"        [{mark}] {key} = {val}")
    print(f"      -> {cfg_ok}/{len(cfg_checks)} present")
    print()
    print("  [2] Observability (run_phase + run_id):")
    print(f"        run_id generated:        {'PASS' if result['run_id'] else 'FAIL'}")
    print(f"        structured records:      {result['struct_records']}")
    print(f"        stages logged:           {sorted(logged)}")
    print(f"        explicitly skipped:      {result.get('skipped_stages', [])}")
    print()
    print("  [3] Transcript correction (utils.transcript_postproc):")
    if not v["transcript_phase_ran"]:
        print("        N/A — transcript phase skipped this run")
        transcript_ok = True
    else:
        print(f"        before: {v['transcript_before']!r}")
        print(f"        after:  {v['transcript_after']!r}")
        print(f"        corrected coaly->Kohli:  {'PASS' if v['transcript_corrected'] else 'FAIL'}")
        transcript_ok = v["transcript_corrected"]
    print()
    print("  [4] SEO escalate-not-degrade retry queue:")
    print(f"        failure marker written:  {'PASS' if v['seo_marker_written'] else 'n/a'}")
    print()
    missing = expected_stages - logged
    print("  [5] Phase coverage:")
    print(f"        expected stages present: {sorted(expected_stages & logged)}")
    if missing:
        print(f"        not run (flag-dependent):{sorted(missing)}")
    print()
    insta_gate_ok = not result.get("instagram_expected", False) or result['instagram_calls'] > 0
    print("  [6] Instagram (stubbed, zero network):")
    print(f"        INSTA(STUB): "
          f"{'PASS' if insta_gate_ok else 'FAIL — stub never invoked'} "
          f"(calls={result['instagram_calls']})")
    print()
    print("  [7] Thumbnail artifacts (stubbed media; not visual approval):")
    print(f"        expected/generated/preserved/missing: "
          f"{v.get('thumbnails_expected', 0)}/{v.get('thumbnails_generated', 0)}/"
           f"{v.get('thumbnails_preserved', 0)}/{v.get('thumbnails_missing', 0)}")
    print()
    print("  [8] Editorial preflight (real validation, fixture ASR/HTTP):")
    print(f"        exports with matching word/edit evidence: {v.get('word_aligned_exports', 0)}")
    print(f"        explicit high-thinking SDK requests:     {v.get('editorial_high_requests', 0)}")
    print(f"        word-ID boundary review requests:        {v.get('boundary_review_requests', 0)}")
    print(f"        full-width face-safe portrait exports:   {v.get('portrait_exports', 0)}")
    print(f"        approved stadium/evidence exports:       {v.get('stadium_exports', 0)}")
    print(f"        centred 16:9 (no gameplay) exports:      {v.get('centre_exports', 0)}")
    print()
    if result["failures"]:
        print("  Failures detail:")
        for f in result["failures"]:
            print(f"    - {f}")
    export_ok = not result.get("export_expected", True) or bool(result["exported"])
    ok = (cfg_ok == len(cfg_checks) and result["run_id"] and export_ok and
          transcript_ok and insta_gate_ok and
          not v.get("thumbnails_missing", 0) and not result["failures"])
    print("=" * 70)
    print(f"  OVERALL: {'PASS ✅' if ok else 'CHECK ⚠'}")
    print("=" * 70)
    print()
    return ok


def print_config_checks(checks: list[tuple]) -> bool:
    print("\nConfig validation:")
    print("=" * 60)
    for key, ok, value in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {key} = {value}")
    all_ok = all(ok for _, ok, _ in checks)
    print("=" * 60)
    print(f"  {'ALL PRESENT ✅' if all_ok else 'MISSING KEYS ⚠'}\n")
    return all_ok
