"""Replaces every external dependency while the real pipeline runs."""

import contextlib
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from unittest.mock import patch

from automation.dryrun import fake_ai, fake_media, fake_network

log = logging.getLogger("dry_run")


@dataclass
class StubCalls:
    """What the pipeline asked the stand-ins for; the acceptance checks read it."""
    ai_requests: list = field(default_factory=list)
    instagram: int = 0


@contextlib.contextmanager
def intercept_externals(video_path: str, calls: StubCalls | None = None):
    """Patch the lowest point where our code touches a network, process, model or browser.

    All internal business logic runs unchanged.
    """
    calls = calls if calls is not None else StubCalls()
    media = fake_media.FakeMedia(video_path)
    network = fake_network.FakeNetwork(media.cover)

    def skip_instagram(*_args, **_kwargs):
        log.debug("  [FAKE Instagram] process_instagram_for_clip")
        calls.instagram += 1

    patches = [
        # AI providers
        patch("utils.ai_client.AIClient.generate_fastest_first", fake_ai.generate_fastest_first),
        patch("utils.ai_client.AIClient.generate_text", fake_ai.generate_text),
        patch("utils.ai_client.AIClient.generate_seo_text", fake_ai.generate_seo_text),
        patch("utils.ai_client.AIClient.generate_image", fake_ai.generate_image),
        patch("utils.ai_client.OpenAI", lambda **_kw: fake_ai.FakeOpenAI(calls.ai_requests)),
        patch("utils.local_llm.ensure_ready", lambda cfg: None),  # no llama-swap in a dry run
        patch("utils.local_llm.release", lambda cfg: False),
        patch("utils.local_llm.free_gpu", lambda: True),  # never unload the owner's model
        patch.dict(os.environ, {"DEEPSEEK_API_KEY": "dry-run-key-not-real"}),
        patch("urllib.request.urlopen", fake_ai.urlopen),
        patch("socket.create_connection", side_effect=RuntimeError("Dry-run blocked unstubbed network access")),
        patch("automation.caption_engine.convert_hindi_to_hinglish_llm", lambda texts, **_: texts),
        # whisper.cpp (the only ASR engine)
        patch("utils.whisper_cpp.run_whisper_cli", partial(fake_ai.run_whisper_cli, media.audio_ranges)),
        # Browser renders. Only that boundary is stubbed; the real
        # rights/range/assets/runtime orchestration runs.
        patch("automation.caption_engine.render_transparent_cards_batch", fake_ai.caption_cards),
        patch("automation.html_render.render_html", fake_media.render_html),
        patch("automation.stadium_layout._check_caption_browser", lambda: None),
        # thumbnail.engine: thumbs-v1 needs a real host face from ffmpeg frames; the dry run fakes ffmpeg.
        patch("automation.thumbs.engine.build_covers", fake_media.build_covers),
        patch("frame_analyzer.find_host_in_frame", lambda frame, **kwargs: {
            "x": 700, "y": 260, "width": 400, "height": 650, "confidence": .99}),
        # Media tools
        patch("subprocess.run", media.run),
        patch("subprocess.check_output", media.run),
        patch("subprocess.Popen", media.popen),
        patch("upload._probe_video", lambda path: {"width": 1080, "height": 1920, "duration": 60.0}),
        # Decoding only. Compositing is local and deterministic, so the real
        # cover design runs on the fixture frames and its errors cannot hide.
        patch("PIL.Image.open", media.open_image),
        # Google APIs. upload holds its own from-import binding.
        patch("googleapiclient.discovery.build", network.build),
        patch("upload.build", network.build),
        patch("google.oauth2.credentials.Credentials.from_authorized_user_file", fake_network.load_credentials),
        patch("google.oauth2.credentials.Credentials.from_authorized_user_info", fake_network.load_credentials),
        # Other HTTP
        patch("youtube_transcript_api.YouTubeTranscriptApi", fake_network.FakeYouTubeTranscriptApi),
        patch("requests.Session", network.session_class()),
        patch("requests.get", network.get),
        patch("automation.instagram.runner.process_instagram_for_clip", skip_instagram),
        patch("scheduler.get_next_upload_time", lambda: datetime.now(timezone.utc).isoformat()),
    ]
    with contextlib.ExitStack() as stack:
        for item in patches:
            stack.enter_context(item)
        yield calls
