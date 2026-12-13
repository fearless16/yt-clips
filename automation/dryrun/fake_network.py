"""Stand-ins for the Google APIs, OAuth, plain HTTP and the YouTube transcript API."""

import copy
import logging
from pathlib import Path
from unittest.mock import MagicMock

from google.oauth2.credentials import Credentials

from automation.dryrun.fixtures import SEGMENTS
from utils.config import load_config

log = logging.getLogger("dry_run")

_THUMBNAIL = {"shortsAspectRatio": {"url": "https://i.ytimg.com/vi/test_video_id/custom.jpg",
                                    "width": 1080, "height": 1920}}


def _request(answer=None, *, run=None):
    """A Google API request whose execute() returns ``answer`` or calls ``run``."""
    request = MagicMock()
    if run is not None:
        request.execute.side_effect = run
    else:
        request.execute.return_value = answer
    return request


class FakeNetwork:
    """A YouTube channel that keeps what this run uploads, and the CDN serving its covers."""

    def __init__(self, cover: bytes):
        self._served_cover = cover
        self._videos: dict[str, dict] = {}

    # ── Google APIs ────────────────────────────────────────────────────────

    def build(self, service_name, version, *_args, **_kwargs):
        log.debug("  [FAKE Google API] build %s %s", service_name, version)
        service = MagicMock()
        if service_name == "youtube":
            self._youtube(service)
        elif service_name == "drive":
            service.files().list().execute.return_value = {"files": []}
            service.files().create().execute.return_value = {"id": "fake_file_id", "name": "dummy"}
            service.files().get_media.return_value = MagicMock()
        elif service_name == "youtubeAnalytics":
            service.reports().query().execute.return_value = {
                "columnHeaders": [{"name": "video"}, {"name": "estimatedMinutesWatched"}],
                "rows": [],
            }
        return service

    def _youtube(self, service) -> None:
        service.videos().insert.side_effect = self._insert
        service.videos().list.side_effect = self._read_back
        service.videos().update.side_effect = self._update
        service.thumbnails().set.side_effect = self._set_thumbnail
        service.videoCategories().list().execute.return_value = {
            "items": [{"id": "17", "snippet": {"assignable": True}},
                      {"id": "24", "snippet": {"assignable": True}}]
        }
        # No captions: the transcript falls through to the transcript API.
        service.captions().list().execute.return_value = {"items": []}
        service.search().list().execute.return_value = {"items": []}

    def _insert(self, **kwargs):
        def execute():
            video_id = f"test_video_id_{len(self._videos) + 1}"
            self._videos[video_id] = copy.deepcopy(kwargs["body"]["status"])
            return {"id": video_id}
        return _request(run=execute)

    def _update(self, **kwargs):
        def execute():
            video_id = kwargs["body"]["id"]
            if video_id not in self._videos:
                raise ValueError("Dry-run refuses status update for unknown video")
            self._videos[video_id] = copy.deepcopy(kwargs["body"]["status"])
            return {"id": video_id, "status": copy.deepcopy(self._videos[video_id])}
        return _request(run=execute)

    def _read_back(self, **kwargs):
        item = {"id": kwargs["id"]}
        if kwargs["part"] == "processingDetails":
            item["processingDetails"] = {"processingStatus": "succeeded"}
        elif "status" in kwargs["part"]:
            item["status"] = copy.deepcopy(self._videos.get(kwargs["id"], {}))
            item["snippet"] = {"channelId": load_config()["youtube"].get("channel_id")}
        else:
            item["snippet"] = {"thumbnails": _THUMBNAIL}
        return _request({"items": [item]})

    def _set_thumbnail(self, **kwargs):
        # The fake CDN serves back exactly the cover that was set, so the
        # real pixel verification runs against the real rendered cover.
        uploaded = getattr(kwargs.get("media_body"), "_filename", None)
        if uploaded and Path(uploaded).is_file():
            self._served_cover = Path(uploaded).read_bytes()
        return _request({"items": [_THUMBNAIL]})

    # ── requests ───────────────────────────────────────────────────────────

    def get(self, *_args, **_kwargs):
        response = MagicMock(status_code=200, text="<html>fake</html>", content=b"fake", ok=True,
                             headers={"Content-Type": "image/jpeg"})
        response.iter_content.side_effect = lambda **_kw: iter([self._served_cover])
        response.__enter__.return_value = response
        response.__exit__.return_value = False
        response.json.return_value = {"items": []}
        return response

    def session_class(self) -> type:
        """A class, not a function: modules annotate with ``requests.Session | None``."""
        return type("FakeSession", (_FakeSession,), {"_network": self})


class _FakeSession:
    _network: FakeNetwork

    def __init__(self):
        self.headers = {}
        self.cookies = MagicMock()

    def get(self, *args, **kwargs):
        log.debug("  [FAKE HTTP] GET %s", str(args[0])[:80] if args else "")
        return self._network.get()

    def post(self, *args, **kwargs):
        return self._network.get()

    def mount(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


# ── youtube-transcript-api ──────────────────────────────────────────────────

class _FakeTranscript:
    language_code = "en"

    def fetch(self):
        return [{"start": s["start"], "duration": s["end"] - s["start"], "text": s["text"]}
                for s in SEGMENTS]


class _FakeTranscriptList:
    def find_transcript(self, langs):
        return _FakeTranscript()

    find_generated_transcript = find_transcript

    def __iter__(self):
        return iter([_FakeTranscript()])


class FakeYouTubeTranscriptApi:
    def __init__(self, http_client=None):
        pass

    def list(self, video_id):
        return _FakeTranscriptList()


# ── OAuth ───────────────────────────────────────────────────────────────────

class _FakeCredentials(Credentials):
    scopes = ["https://www.googleapis.com/auth/youtube.force-ssl"]
    valid = True
    expired = False
    refresh_token = "fake_refresh"

    def __init__(self, *args, **kwargs):
        pass

    def refresh(self, request):
        pass

    def to_json(self):
        return '{"token": "fake"}'


def load_credentials(*_args, **_kwargs):
    log.debug("  [FAKE OAuth] Credentials.from_authorized_user")
    return _FakeCredentials()
