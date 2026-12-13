"""Listens to the long-form edit for slurs and strong abuse, because the captions leave some out.

Real case 2026-12-13: YouTube's captions of OKbKAHzigC4 had no trace of an abuse that was clearly
audible 4 minutes into the finished edit, so a check of the transcript text alone could not see it.

One Whisper pass is not enough: the decoder works in 30 s windows and drops a word or a whole
sentence in some of them, and which ones depends on where the windows start. So the same sound is
heard once per entry of PASSES, with the windows moved. One hit in any pass counts: a wrong one
costs a sentence, a missed one costs the channel a strike.

Even then 75 of 875 seconds of speech were in no pass, and one of them held a second abuse
(668.9 s in the joined sound of that edit). So the stretches with speech but no words are cut out
and heard again on their own, up to RETRIES times. What is still unheard is reported in seconds.

One Whisper leaves half of the GPU idle, so all passes run at once, each over SPLIT stretches of
the sound. A stretch ends in the silence between two parts, never inside a word. An idle LLM is
unloaded first; beside one that is answering, there is only memory for one Whisper at a time.
"""

import logging
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from automation.language_check import banned_word
from automation.word_timing import HOP, LONGEST_WORD, PAUSE, holes, loudness, quiet_runs
from utils import local_llm, whisper_cpp

log = logging.getLogger(__name__)

MODEL = "large-v3-turbo"
GAP = 1.0                  # silence between two joined parts, so no word runs across the join
PASSES = (0.0, 13.0)       # how far Whisper's windows are moved in each pass, seconds
WINDOW = 30.0              # Whisper's decoder window
SPLIT = 2                  # stretches per pass: SPLIT x PASSES whisper-cli run side by side
THREADS = 2                # per whisper-cli: the work is on the GPU, the CPU is busy with the render
RETRIES = 3                # rounds over the stretches no pass has written words for
UNHEARD_LIMIT = 10.0       # more speech than this without words: the owner must listen (real edit: 1.6 s)
AROUND_HOLE = 1.0          # sound kept on each side of such a stretch
LONGEST_SENTENCE = 6.0     # search this far on each side of the word for the pause around its sentence
WORD_ROOM = 0.25           # Whisper's word times are this loose


def join_sound(pieces, output):
    """One 16 kHz mono wav of [(file, start, end)] with GAP between them. Returns where each begins."""
    cmd, chain, begins, at = ["ffmpeg", "-nostdin", "-y", "-v", "error"], [], [], 0.0
    for i, (path, start, end) in enumerate(pieces):
        cmd += ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(path)]
        length = end - start + GAP      # exact: a stream that stops early must not move the parts after it
        chain.append(f"[{i}:a:0]aresample=16000,aformat=channel_layouts=mono,apad,atrim=end={length:.3f}[a{i}]")
        begins.append(at)
        at += length
    chain.append("".join(f"[a{i}]" for i in range(len(pieces))) + f"concat=n={len(pieces)}:v=0:a=1[out]")
    subprocess.run([*cmd, "-filter_complex", ";".join(chain), "-map", "[out]", "-c:a", "pcm_s16le", str(output)],
                   check=True, capture_output=True, timeout=900)
    return begins


def stretches(begins, total):
    """[(start, end)] in the joined sound: about equal, cut only between two parts."""
    marks = {min(begins, key=lambda b: abs(b - total * n / SPLIT)) for n in range(1, SPLIT)}
    marks = [0.0, *sorted(marks - {0.0}), total]
    return list(zip(marks, marks[1:]))


def banned_in_words(words):
    """[(start, end, word)] of every banned word or split pair in timed words."""
    found, i = [], 0
    while i < len(words):
        pair = words[i:i + 2]
        if banned_word(words[i]["word"]):
            found.append((words[i]["start"], words[i]["end"], words[i]["word"].strip()))
        elif len(pair) == 2 and not banned_word(pair[1]["word"]):
            text = " ".join(w["word"].strip() for w in pair)
            if banned_word(text):
                found.append((pair[0]["start"], pair[1]["end"], text))
                i += 1
        i += 1
    return found


def sentence_around(start, end, runs, low, high):
    """(start, end) of the sound between the pauses around [start, end], inside [low, high].
    `runs` are the quiet stretches. With no pause near enough, the longest short gap is taken."""
    start, end = max(low, start - WORD_ROOM), min(high, end + WORD_ROOM)

    def edge(gaps, side):
        pauses = [g for g in gaps if g[1] - g[0] >= PAUSE]
        if pauses:
            return pauses[-1] if side < 0 else pauses[0]
        return max(gaps, key=lambda g: g[1] - g[0]) if gaps else None

    before = edge([g for g in runs if g[1] <= start + WORD_ROOM and g[1] >= max(low, start - LONGEST_SENTENCE)], -1)
    after = edge([g for g in runs if g[0] >= end - WORD_ROOM and g[0] <= min(high, end + LONGEST_SENTENCE)], 1)
    first = before[1] if before else (low if start - low <= LONGEST_SENTENCE else start)
    last = after[0] if after else (high if high - end <= LONGEST_SENTENCE else end)
    return first, last


def find_abuse(pieces, scratch):
    """Listens to [(file, start, end)]. Returns {"spans": {index: [(start, end)]}, "heard": [...], "passes", "unheard_seconds"}.

    Spans are seconds inside their own piece and cover the whole sentence. Raises when Whisper
    cannot listen: an edit nobody heard must not pass as clean.
    """
    with tempfile.TemporaryDirectory(prefix="listen-", dir=scratch) as folder:
        sound = Path(folder) / "sound.wav"
        begins = join_sound(pieces, sound)
        total = begins[-1] + pieces[-1][2] - pieces[-1][1] + GAP
        jobs = []
        for shift in PASSES:
            for start, end in stretches(begins, total):
                # A moved window starts before the stretch, so every second is heard in every pass.
                # Before the first stretch there is only silence: _listen puts it there.
                jobs.append((start + shift - WINDOW if shift else start, end))
        hits, words = [], []
        for (at, _), part in zip(jobs, _listen(sound, jobs, Path(folder))):
            part = [{**w, "start": max(0.0, w["start"] + at), "end": w["end"] + at} for w in part
                    if w["end"] + at > 0]
            hits += banned_in_words(part)
            words += part
        if not words:   # one empty stretch is normal (it may hold only silence), all of them is a failure
            raise whisper_cpp.WhisperCppError("Whisper heard no words in the long-form sound")
        levels = loudness(sound)
        for number in range(RETRIES):
            missed = unheard_stretches(words, levels)
            if not missed:
                break
            part = _listen_to_holes(sound, missed, Path(folder), number)
            hits += banned_in_words(part)
            words += part
        missed = round(sum(sound for _, _, sound in unheard_stretches(words, levels)), 1)
        runs = quiet_runs(levels)
    spans, heard = {}, []
    for start, end, word in sorted(hits):
        index = max(i for i, begin in enumerate(begins) if begin <= start + 1e-6)
        begin, length = begins[index], pieces[index][2] - pieces[index][1]
        first, last = sentence_around(start, end, runs, begin, begin + length)
        first, last = round(max(0.0, first - begin), 3), round(min(length, last - begin), 3)
        if last <= first:
            continue
        heard.append({"piece": index, "word": word, "at": round(start - begin, 2), "removed": [first, last]})
        spans.setdefault(index, []).append((first, last))
    return {"spans": spans, "heard": heard, "passes": len(PASSES), "unheard_seconds": missed}


def unheard_stretches(words, levels):
    """word_timing.holes for the words of several passes, which overlap."""
    covered, at = [], 0.0
    for word in sorted(words, key=lambda w: w["start"]):
        start, end = max(at, word["start"]), min(word["end"], word["start"] + LONGEST_WORD)
        if end > start:
            covered.append({"start": start, "end": end})
            at = end
    return holes(covered, levels, 0.0, len(levels) * HOP)


def _listen_to_holes(sound, missed, scratch, number):
    """Words heard when the missed stretches are played alone, at their place in `sound`."""
    ranges = [(max(0.0, a - AROUND_HOLE), b + AROUND_HOLE) for a, b, _ in missed]
    alone = scratch / f"missed{number}.wav"
    begins = join_sound([(sound, a, b) for a, b in ranges], alone)
    end = begins[-1] + ranges[-1][1] - ranges[-1][0]
    words = []
    for word in _listen(alone, [(0.0, end)], scratch)[0]:
        index = max(i for i, begin in enumerate(begins) if begin <= word["start"] + 1e-6)
        move = ranges[index][0] - begins[index]
        words.append({**word, "start": word["start"] + move, "end": word["end"] + move})
    return words


def _listen(sound, jobs, scratch):
    """The timed words of each (start, end) of `sound`, all at the same time when the GPU is free.
    A start below zero means that many seconds of silence before the sound."""
    def one(number):
        start, end = jobs[number]
        audio = scratch / f"stretch{number}.wav"
        begin, silence = max(0.0, start), ["-af", f"adelay={round(-start * 1000)}:all=1"] if start < 0 else []
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{begin:.3f}", "-t", f"{end - begin:.3f}",
                        "-i", str(sound), *silence, "-c:a", "pcm_s16le", str(audio)], check=True, capture_output=True, timeout=300)
        heard = whisper_cpp.run_whisper_cli(audio, model_name=MODEL, language="hi", scratch=scratch,
                                            threads=THREADS, timeout=1800)["segments"]
        return [w for s in heard for w in s.get("words") or []]

    from automation.speech_alignment import _LOCK   # the clip alignment must not start beside these
    with _LOCK, ThreadPoolExecutor(len(jobs) if local_llm.free_gpu() else 1) as pool:
        return list(pool.map(one, range(len(jobs))))
