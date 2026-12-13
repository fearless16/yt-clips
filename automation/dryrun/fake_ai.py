"""Stand-ins for the AI providers, whisper.cpp and the caption renderer."""

import io
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

from automation.dryrun.fixtures import SEGMENTS, SEO_JSON

log = logging.getLogger("dry_run")


def generate_fastest_first(self, prompt="", system_instruction=None,
                           prefer_provider=None, prefer_model=None):
    log.debug("  [FAKE AI] generate_fastest_first (prompt=%.60s...)",
             prompt.replace("\n", " ")[:60])
    return SEO_JSON


def generate_text(self, prompt="", system_instruction=None,
                  prefer_model=None, prefer_provider=None, **options):
    log.debug("  [FAKE AI] generate_text (prompt=%.60s...)",
             prompt.replace("\n", " ")[:60])
    if "candidate_id" in prompt:
        return json.dumps({
            "selected": [
                {"candidate_id": 1, "score": 90, "complete_thought": True, "reason": "retained setup and payoff"},
                {"candidate_id": 2, "score": 85, "complete_thought": True, "reason": "retained setup and payoff"},
            ],
            "rejected": [],
            "notes": {"overall_quality": "high"},
        })
    return "Kohli hit a six. Bumrah bowled a yorker. Amazing catch."


def generate_seo_text(self, prompt="", system_instruction=None, reasoning_effort=None):
    log.debug("  [FAKE AI] generate_seo_text (prompt=%.60s...)",
             prompt.replace("\n", " ")[:60])
    match = re.search(r"COMPLETE CLIP TRANSCRIPT:\s*(.*?)\n\nAPPROVED", prompt, re.DOTALL)
    script = match.group(1).strip() if match else "Kohli hits a six over the boundary."
    title = "Kohli hits a massive six" if "kohli" in script.lower() or "coaly" in script.lower() else script.split(".")[0][:60]
    return json.dumps({"title": title, "description": script + "\n\nIndependent cricket commentary and analysis, not official match footage.",
                       "cover_text": "KOHLI SIX" if "kohli" in title.lower() else "CRICKET MOMENT",
                       "hashtags": ["#Shorts", "#Cricket"], "tags": ["cricket commentary"],
                       "search_terms": [], "primary_search_terms": []})


def generate_image(self, prompt="", **kwargs):
    log.debug("  [FAKE AI] generate_image (prompt=%.60s...)", prompt[:60])
    return b"JPEG" * 1024


def _discovery(payload: dict) -> dict:
    proposals = []
    for cue in payload["cues"]:
        if cue["cue_id"] not in (1, 2, 3, 4):
            continue
        tokens = cue["text"].split()
        proposals.append({"start_cue_id": cue["cue_id"], "end_cue_id": cue["cue_id"],
            "opening_phrase": " ".join(tokens[:3]), "closing_phrase": " ".join(tokens[-3:]),
            "score": 95-cue["cue_id"], "reason": "Retained cricket setup and actual payoff"})
    return {"proposals": proposals}


def _boundary_review(payload: dict) -> dict:
    cuts = []
    for c in payload["candidates"]:
        a, b = c["original_source_range"]
        ids = [w["word_id"] for w in c["words"] if w["start"] >= a and w["end"] <= b]
        cuts.append({"candidate_id": c["candidate_id"], "first_word_id": ids[0],
            "last_word_id": ids[-1], "reason": "Contiguous actual cricket setup and payoff"})
    return {"cuts": cuts, "rejected": []}


def _final_review(payload: dict) -> dict:
    choices = [{"candidate_id": c["candidate_id"], "score": 95-c["candidate_id"],
                "complete_thought": True, "reason": "Retained setup and cricket payoff"}
               for c in payload["candidates"]]
    return {"selected": choices[:3], "reserves": choices[3:6], "rejected": []}


def _clip_packaging(payload: dict) -> dict:
    """Answer only with words the clip actually said."""
    words = payload["clip_transcript"].split()
    return {"title": " ".join(words[:7]), "cover_text": " ".join(words[:2]),
            "description": payload["clip_transcript"][:240] + " Independent live commentary reaction.",
            "tags": [" ".join(words[:2]), "cricket reaction", "hindi cricket commentary"],
            "hashtags": ["#Cricket"]}


_ANSWERS = {"discovery": _discovery, "boundary_review": _boundary_review, "final_review": _final_review}


class FakeOpenAI:
    """The OpenAI SDK client. Every request is recorded in ``requests``."""

    def __init__(self, requests: list):
        self._requests = requests
        self.chat = self
        self.completions = self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def create(self, **kwargs):
        request = {key: kwargs.get(key) for key in ("model", "reasoning_effort", "extra_body", "max_tokens")}
        self._requests.append(request)
        # A prompt that is not JSON (the edit plan) has no fixture; its caller falls back to cue rules.
        payload, _ = json.JSONDecoder().raw_decode(kwargs["messages"][-1]["content"])
        stage = request["stage"] = payload.get("stage")
        answer = _ANSWERS.get(stage) or (_clip_packaging if "clip_transcript" in payload else None)
        if answer is None:
            raise RuntimeError("Missing dry-run structured provider fixture")
        content = json.dumps(answer(payload))
        # A completed final object must follow an initially truncated
        # response; exercise real JSONResponseError -> bounded retry.
        finish_reason = "length" if len(self._requests) == 1 else "stop"
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=finish_reason, message=SimpleNamespace(content=content))])


def urlopen(request, **kwargs):
    """Run real caption schema/fidelity checks; substitute HTTP only."""
    if not getattr(request, "data", None):
        raise RuntimeError("Dry-run has no urllib fixture for this request")
    body = json.loads(request.data)
    payload = json.loads(body["messages"][-1]["content"])
    if not body.get("model") or "source_words" not in payload:
        raise RuntimeError("Dry-run refuses unrecognized urllib network access")
    entries = [{"id": word["id"], "roman": word["source"], "uncertain": False, "reason": ""}
               for word in payload["source_words"]]
    return io.BytesIO(json.dumps({"model": body["model"], "choices": [
        {"finish_reason": "stop", "message": {"content": json.dumps({"words": entries})}}]}).encode())


def caption_cards(cues, output_dir, *, style="neon-reference-v2"):
    from automation.caption_engine import CaptionCard
    from automation.marker_caption import STYLES as MARKER_STYLES
    if style not in ("neon-reference-v2", "portrait-glass-v1", "gameplay-hud-v1", "stadium-reference-v1",
                     "centre-pop-v1", *MARKER_STYLES):
        raise ValueError("Unsupported fixture caption design")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cards = []
    for index, cue in enumerate(cues):
        path = Path(output_dir) / f"card-{index}.png"
        path.write_bytes(b"fake-caption-image")
        cards.append(CaptionCard(str(path), cue.start, cue.end, cue.text))
    return cards


def run_whisper_cli(audio_ranges: dict, wav, *, model_name="large-v3-turbo", language="hi", **kwargs):
    """Stands in for utils.whisper_cpp.run_whisper_cli (no GPU, no whisper-cli).

    ``audio_ranges`` says which part of the source each extracted WAV covers.
    """
    log.debug("  [FAKE whisper.cpp] run_whisper_cli(wav=%s, model=%s)", str(wav)[:60], model_name)
    offset, end = audio_ranges.get(str(wav), (0, 180))
    segments = []
    for cue in SEGMENTS:
        if cue["start"] < offset or cue["end"] > end:
            continue
        tokens = cue["text"].split()
        if cue["start"] == 5:
            # Caption/ASR wording mismatch must use a word-ID edit,
            # not nearest-time approval or a hidden phrase substitution.
            tokens[0] = "Aaj"
        step = (cue["end"]-cue["start"]-.2)/len(tokens)
        words = [{"start": cue["start"]-offset+.1+i*step, "end": cue["start"]-offset+.1+(i+1)*step,
                  "word": token, "probability": .99} for i, token in enumerate(tokens)]
        segments.append({"start": cue["start"]-offset, "end": cue["end"]-offset,
                         "text": cue["text"], "words": words})
    return {"segments": segments, "language": "en", "backend": "rocm", "model": f"ggml-{model_name}.bin"}
