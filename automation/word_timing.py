"""Word edges that match the sound, for cutting and captions.

whisper.cpp's own word times are spread over the decoded window, not measured: on real
stream audio whole sentences were placed in the silence before they were spoken, so cuts
chopped words and captions ran early. Two measurements replace them:

1. `dtw`: where the decoder's cross-attention heard the word (utils/whisper_cpp, -dtw).
2. The audio itself: 10 ms loudness gives the quiet gaps between words.

A word starts where sound returns after the last quiet gap before its DTW time, and ends
where the next gap begins. Without a gap between two words the edge is the quietest
instant near the DTW time. The text, order and probability of words are never changed,
and the original ASR times stay on each word as `asr_start` / `asr_end`.
"""

import wave
from difflib import SequenceMatcher

import numpy as np

HOP = 0.01                 # seconds per loudness frame
BELOW_SPEECH_DB = 18.0     # quiet = this far under the range's own speech level (same rule as post_edit)
QUIET_RANGE_DB = (-55.0, -30.0)
MIN_GAP = 0.08             # a quiet run this long separates words; shorter ones are stop consonants
PAUSE = 0.2                # a quiet run this long is a pause, never the middle of a word
LATE = 0.45                # DTW marks a word up to this long after its first sound
EARLY = 0.12               # ... and rarely this long before it
LONGEST_WORD = 1.2         # a "word" longer than this hides speech the decoder skipped
MIN_HOLE = 0.8             # less sound than this between words is a breath, a laugh or a click
MIN_WORD = 0.04            # words DTW puts on one instant share the space to the next word
# The decoder sometimes writes a sentence twice; the copy has no sound of its own, so its
# words pile up on one instant. 3 of 14 real windows had one (14-24 words in 0.9-2.1 s).
ECHO_WORD = 0.065          # nobody speaks five words in a row this fast
ECHO_RUN = 5
ECHO_ALIKE = 0.6           # the two spellings differ ("laga liya kya" / "laga liya ki")


def loudness(path):
    """dBFS per 10 ms of a 16-bit mono wav."""
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise ValueError("word timing needs a 16-bit mono wav")
        rate = handle.getframerate()
        samples = np.frombuffer(handle.readframes(handle.getnframes()), np.int16).astype(np.float64) / 32768
    size = int(rate * HOP)
    frames = samples[:len(samples) // size * size].reshape(-1, size)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-6)


def quiet_runs(levels):
    """[(start, end)] seconds quieter than speech for at least MIN_GAP."""
    if not len(levels):
        return []
    speech = float(np.percentile(levels, 70))
    limit = min(QUIET_RANGE_DB[1], max(QUIET_RANGE_DB[0], speech - BELOW_SPEECH_DB))
    quiet = np.concatenate([[False], levels < limit, [False]])
    edges = np.flatnonzero(quiet[1:] != quiet[:-1])
    return [(a * HOP, b * HOP) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * HOP >= MIN_GAP - 1e-9]


def _quietest(levels, low, high):
    """The quietest instant (s) in [low, high], smoothed over 30 ms."""
    a, b = max(0, int(low / HOP)), min(len(levels), int(high / HOP) + 1)
    if b - a < 2:
        return low
    smooth = np.convolve(levels[a:b], np.ones(3) / 3, mode="same") if b - a >= 3 else levels[a:b]
    if b - a >= 3:
        smooth[0], smooth[-1] = levels[a], levels[b - 1]
    return (a + int(np.argmin(smooth))) * HOP


def unheard(words, levels, start, end):
    """Seconds of speech-level sound in [start, end] that no word covers (see `holes`)."""
    return sum(sound for _, _, sound in holes(words, levels, start, end))


def holes(words, levels, start, end):
    """[(start, end, seconds of speech-level sound)] of the stretches in [start, end] that no word covers.

    Turbo skips whole sentences in some short windows (51 -> 18 words on a real range).
    Words used to be spread over the hole, which hid it. Only holes with at least
    MIN_HOLE of sound count, and a word owns at most LONGEST_WORD of sound.
    """
    if not len(levels):
        return []
    speech = float(np.percentile(levels, 70))
    loud = levels >= speech - BELOW_SPEECH_DB / 2
    edges = [start] + [t for w in words if w["end"] > start and w["start"] < end
                       for t in (w["start"], min(w["end"], w["start"] + LONGEST_WORD))] + [end]
    found = []
    for a, b in zip(edges[::2], edges[1::2]):
        hole = float(loud[int(max(a, start) / HOP):int(min(b, end) / HOP)].sum()) * HOP if b > a else 0.0
        if hole >= MIN_HOLE:
            found.append((max(a, start), min(b, end), hole))
    return found


def drop_echo(words):
    """Indexes of the words that stay when a sentence the decoder wrote twice loses its copy.

    `words` need refined times; refine the words that stay again, so they get the freed room."""
    kept, i = list(range(len(words))), 0
    while i < len(kept):
        j = i
        while j < len(kept) and words[kept[j]]["end"] - words[kept[j]]["start"] <= ECHO_WORD:
            j += 1
        if j - i >= ECHO_RUN:
            span = _echo([words[k]["word"].strip() for k in kept[i:j + (j - i)]], j - i)
            if span:
                a, b = i + span[0], i + span[1]
                del kept[a:b]
                i = a
                continue
        i = max(j, i + 1)
    return kept


def _echo(text, run):
    """(a, b): the stretch of text[:run] written again right after it, as long and as alike as possible."""
    best, span = 0.0, None
    for size in range(ECHO_RUN, run + 1):
        for a in range(run - size + 1):
            again = " ".join(text[a + size:a + 2 * size])
            alike = SequenceMatcher(None, " ".join(text[a:a + size]), again, autojunk=False).ratio()
            if alike >= ECHO_ALIKE and size * (alike - 0.5) > best:
                best, span = size * (alike - 0.5), (a, a + size)
    return span


def refine(words, levels):
    """Words (seconds in the same audio as `levels`) with measured edges.

    Words come back unchanged when any of them has no DTW time: a mix of two clocks
    would overlap. Never raises for odd ASR output; the alignment checks still judge it.
    """
    if not words or any(w.get("dtw") is None for w in words):
        return [dict(w) for w in words]
    total, runs = len(levels) * HOP, quiet_runs(levels)
    silent_end = runs[-1][0] if runs and runs[-1][1] >= total - HOP else None   # no sound follows this
    starts = []
    for word in words:
        heard = min(max(float(word["dtw"]), 0.0), total)
        floor = starts[-1] if starts else 0.0
        before = [b for a, b in runs if heard - LATE <= b <= heard + EARLY and b > floor + MIN_WORD * bool(starts)]
        inside = next((b for a, b in runs if a <= heard < b), None)
        if silent_end is not None and heard >= silent_end and not before:
            # heard after the last sound: the word is the end of that sound, never the silence
            start = _quietest(levels, max(floor, silent_end - LATE), max(floor, silent_end - MIN_GAP))
        elif inside is not None and inside - heard > EARLY and not before:
            start = inside                          # heard in silence: the sound that follows is the word
        elif before:
            start = min(before, key=lambda b: abs(b - heard))
        else:
            start = _quietest(levels, max(floor, heard - EARLY), min(total, heard + 0.03))
        starts.append(max(floor, start))
    # Every word keeps room before the audio ends, so the last one never has zero length.
    starts = [max(0.0, min(s, total - MIN_WORD * (len(starts) - k))) for k, s in enumerate(starts)]
    # Words on one instant (DTW resolution is 20 ms) share the room up to the next word.
    i = 0
    while i < len(starts):
        j = i
        while j + 1 < len(starts) and starts[j + 1] - starts[i] < MIN_WORD * (j + 1 - i):
            j += 1
        if j > i:
            limit = starts[j + 1] if j + 1 < len(starts) else total
            step = min(0.15, (limit - starts[i]) / (j - i + 1))
            for k in range(i, j + 1):
                starts[k] = starts[i] + step * (k - i)
        i = j + 1
    refined = []
    for index, word in enumerate(words):
        start = starts[index]
        following = starts[index + 1] if index + 1 < len(starts) else total
        gaps = [(a, b) for a, b in runs if a >= start + MIN_WORD and a < following]
        # The first real pause ends the word; a shorter gap only when the next word follows it.
        ends = [a for a, b in gaps if b - a >= PAUSE or b >= following - 0.05]
        end = min(ends[0] if ends else following, following)
        refined.append({**word, "start": round(start, 3), "end": round(end, 3),
                        "asr_start": word["start"], "asr_end": word["end"]})
    return refined
