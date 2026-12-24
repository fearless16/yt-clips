"""Cuts the viewer does not notice, and a check that says when one is still visible.

Cutting a pause is silent in the audio but the speaker's head is in another place after
it: a jump cut. Three steps, all measured on the picture itself (grey 320x180 frames of
the speaker panel, mean absolute difference 0-255):

1. `plan`  - inside each pause, cut on the pair of frames that look most alike.
2. `punches` - where no pair is close enough, the shot changes size at the cut, the way an
   editor hides it. Cuts that would leave a flash of a shot are dropped.
3. `check` - reads the finished file again: edges, every join, and jumps nobody planned.
"""

import logging
import subprocess

import numpy as np

log = logging.getLogger(__name__)

FPS = 30
SIZE = (320, 180)
BREATH = (0.05, 0.30)     # how far into the silence each side of a cut may sit
MIN_BREATH = 0.16         # silence always left between two sentences
CLEAN_JUMP = (1.5, 3.0)   # a join this close to normal motion is invisible; see clean_limit
VISIBLE_MIN = 0.5         # a cut the eye can see must remove at least this much dead air
LEAD = 0.3                # a clip never opens with more silence than this
MIN_SHOT = 0.8            # shorter than this between two visible cuts reads as a glitch
PUNCH = 1.16              # shot size after a visible cut, back to 1.0 at the next one
SPIKE = 12.0              # a one-frame change this large is a cut, whoever made it
TOUCH = 0.1               # a pause this close to a removed sentence belongs to the same cut
EDGE_LOUD_DB = 12.0       # an edge within this of speech level starts or ends inside a sound


def panel_frames(path, rect=None, fps=FPS):
    """uint8 [n, 180, 320] grey frames of `rect` (x, y, w, h) of a video; whole frame when None."""
    crop = f"crop={rect[2]}:{rect[3]}:{rect[0]}:{rect[1]}," if rect else ""
    run = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-an", "-vf",
                          f"{crop}fps={fps},scale={SIZE[0]}:{SIZE[1]}:flags=area,format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True, timeout=1800)
    size = SIZE[0] * SIZE[1]
    data = np.frombuffer(run.stdout, np.uint8)
    return data[:len(data) // size * size].reshape(-1, SIZE[1], SIZE[0])


def jump(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def motion(frames):
    """Change of every frame from the one before it (first is 0)."""
    return np.array([0.0] + [jump(a, b) for a, b in zip(frames, frames[1:])])


def clean_limit(moves):
    """A join may change the picture as much as this clip's own lively movement does."""
    usual = float(np.percentile(moves[1:], 95)) if len(moves) > 2 else CLEAN_JUMP[0]
    return min(CLEAN_JUMP[1], max(CLEAN_JUMP[0], usual))


def _match(frames, s0, s1, limit, max_breath, fps, gone=None):
    """(cut_from, cut_to, jump): frame indexes whose pictures join best inside silence [s0, s1].
    `gone` (start, end) is sound inside it that must not survive on either side.

    Piece A keeps frames < cut_from, piece B starts at cut_to; the eye compares
    frames cut_from - 1 and cut_to. Of the invisible pairs the one removing most wins.
    """
    last = len(frames) - 1
    outs = range(int(np.ceil((s0 + BREATH[0]) * fps)), int((s0 + BREATH[1]) * fps) + 1)
    ins = range(int(np.ceil((s1 - BREATH[1]) * fps)), int((s1 - BREATH[0]) * fps) + 1)
    pairs = []
    for a in outs:
        for b in ins:
            breath = a / fps - s0 + s1 - b / fps
            if gone and (a / fps > gone[0] or b / fps < gone[1]):
                continue
            if 1 <= a < b <= last and MIN_BREATH <= breath <= max_breath + 1e-6:
                pairs.append((jump(frames[a - 1], frames[b]), breath, a, b))
    if not pairs and gone:      # no room to choose: cut on the sound's own edges
        a, b = max(1, int(gone[0] * fps + 1e-6)), min(last, int(np.ceil(gone[1] * fps - 1e-6)))
        pairs = [(jump(frames[a - 1], frames[b]), 0.0, a, b)]
    if not pairs:
        return None
    clean = [p for p in pairs if p[0] <= limit]
    best = min(clean, key=lambda p: (p[1], p[0])) if clean else min(pairs)
    return best[2], best[3], round(best[0], 2)


def _with_removed(silences, remove, duration):
    """[(start, end, gone)]: every pause, and every stretch in `remove` together with the pauses
    that touch it, so a removed sentence is cut where a pause would be."""
    spans = [(a, min(b, duration), None) for a, b in silences]
    for start, end in sorted(remove):
        start, end = max(0.0, start), min(end, duration)
        if end <= start:
            continue
        near = [s for s in spans if s[0] <= end + TOUCH and s[1] >= start - TOUCH]
        spans = [s for s in spans if s not in near]
        gone = [s[2] for s in near if s[2]] + [(start, end)]
        gone = (min(g[0] for g in gone), max(g[1] for g in gone))
        spans.append((min([gone[0]] + [s[0] for s in near]), max([gone[1]] + [s[1] for s in near]), gone))
    return sorted(spans, key=lambda s: s[0])


def plan(silences, duration, frames, *, max_pause=0.45, pad=0.12, min_cut=0.3, tail_keep=0.5, fps=FPS, remove=(),
         min_duration=0.0):
    """(keeps, joins, evidence). keeps: the [start, end] pieces that stay, on whole frames. One join
    per interior cut: {"at": output second, "removed", "jump", "clean"}. evidence["dropped"] says
    which pause stayed and why. `remove`: (start, end) sounds that never stay, whatever the cut looks like.
    `min_duration`: silence goes back in until the clip is this long: the quiet end first, then as few
    pauses as possible, the quiet start last. A clip that was shorter from the start is not trimmed."""
    limit = clean_limit(motion(frames))
    head, tail, cuts, dropped = 0.0, round(duration, 4), [], []
    first, last = 0.0, tail     # how far the silence at each edge may come back
    for s0, s1, gone in _with_removed(silences, remove, duration):
        if not gone and s1 - s0 <= (min(LEAD, max_pause) if s0 <= 0.05 else max_pause):
            continue
        if s0 <= 0.05:
            head = max(0.0, round((s1 - pad) * fps) / fps)
            if gone:
                first = np.ceil(gone[1] * fps - 1e-6) / fps
                head = max(head, first)
        elif s1 >= duration - 0.05:
            tail = min(duration, round((s0 + tail_keep) * fps) / fps)
            if gone:
                last = int(gone[0] * fps + 1e-6) / fps
                tail = min(tail, last)
        else:
            found = _match(frames, s0, s1, limit, max_pause, fps, gone)
            if gone:
                a, b, change = found
                cuts.append({"a": a / fps, "b": b / fps, "jump": change, "clean": change <= limit, "gone": True})
                continue
            if found is None or (found[1] - found[0]) / fps < min_cut:
                continue
            a, b, change = found
            if change > limit and (b - a) / fps < VISIBLE_MIN:
                dropped.append({"pause": [round(s0, 2), round(s1, 2)], "jump": change,
                                "why": "the cut would show and saves too little"})
                continue
            cuts.append({"a": a / fps, "b": b / fps, "jump": change, "clean": change <= limit})
    # A flash of a shot between two visible cuts: keep the pause that costs the viewer less.
    while True:
        shown = [c for c in cuts if not c["clean"]]
        close = [(x, y) for x, y in zip(shown, shown[1:])
                 if y["a"] - x["b"] < MIN_SHOT and not (x.get("gone") and y.get("gone"))]
        if not close:
            break
        loser = min(close[0], key=lambda c: (bool(c.get("gone")), c["b"] - c["a"]))
        dropped.append({"pause": [round(loser["a"], 2), round(loser["b"], 2)], "jump": loser["jump"],
                        "why": f"would leave a shot under {MIN_SHOT}s"})
        cuts.remove(loser)
    keeps, joins = _pieces(head, tail, cuts)
    floor, given = min(min_duration, duration), {}

    def short():
        return floor - sum(b - a for a, b in keeps)

    def edge(room):     # whole frames, never past the silence that was there
        return min(np.ceil(short() * fps - 1e-3) / fps, room)

    # A pause comes back only when the whole quiet end would not be enough.
    while (missing := short() - (last - tail)) > 1e-3 and (pauses := [c for c in cuts if not c.get("gone")]):
        enough = [c for c in pauses if c["b"] - c["a"] >= missing - 1e-3]
        back = min(enough or pauses, key=lambda c: (c["b"] - c["a"]) * (1 if enough else -1))
        dropped.append({"pause": [round(back["a"], 2), round(back["b"], 2)], "jump": back["jump"],
                        "why": f"without it the clip would be shorter than {min_duration:g}s"})
        cuts.remove(back)
        keeps, joins = _pieces(head, tail, cuts)
    if short() > 1e-3 and last > tail:
        given["end"] = round(edge(last - tail), 3)
        tail += edge(last - tail)
        keeps, joins = _pieces(head, tail, cuts)
    if short() > 1e-3 and head > first:
        given["start"] = round(edge(head - first), 3)
        head -= edge(head - first)
        keeps, joins = _pieces(head, tail, cuts)
    return keeps, joins, {"clean_limit": round(limit, 2), "dropped": dropped,
                          **({"given_back": given} if given else {})}


def _pieces(head, tail, cuts):
    """(keeps, joins) of a clip that runs from head to tail without the cuts."""
    keeps, joins, cursor, out = [], [], head, 0.0
    for cut in cuts:
        if cut["a"] - cursor < 0.04:      # only silence before it: start after the cut
            cursor = cut["b"]
            continue
        keeps.append((round(cursor, 4), round(cut["a"], 4)))
        out += cut["a"] - cursor
        joins.append({"at": round(out, 3), "removed": round(cut["b"] - cut["a"], 3),
                      "jump": cut["jump"], "clean": cut["clean"]})
        cursor = cut["b"]
    keeps.append((round(cursor, 4), round(tail, 4)))
    return keeps, joins


def punches(joins):
    """Shot size of every kept piece: it changes only at a cut that would show."""
    sizes = [1.0]
    for join in joins:
        sizes.append(sizes[-1] if join["clean"] else (PUNCH if sizes[-1] == 1.0 else 1.0))
    return sizes


def shots(path, rect, keeps, joins):
    """Punch-in arguments for post_edit.cut_command, and on every visible join the framing
    it was given (`centre`, `grew`), which `check` measures in the finished file.

    Pieces joined by an invisible cut are one shot: they share one centre, or the reframing
    itself would jump. A shot's centre is the middle of the faces seen across it, because one
    picture can catch the speaker leaning away.
    """
    sizes, centres, i = punches(joins), [None] * len(keeps), 0
    while i < len(keeps):
        j = i + 1
        while j < len(keeps) and joins[j - 1]["clean"]:
            j += 1
        if sizes[i] > 1:
            centres[i:j] = [face_centre(path, rect, _spread(keeps[i:j]))] * (j - i)
        i = j
    for k, join in enumerate(joins):
        if not join["clean"]:
            join.update(centre=centres[k + 1] or centres[k], grew=sizes[k + 1] > sizes[k])
    return {"sizes": sizes, "rect": rect, "centres": centres}


def _spread(pieces, shares=(0.15, 0.5, 0.85)):
    """Clip seconds at these shares of the kept time in `pieces`."""
    times, total = [], sum(b - a for a, b in pieces)
    for share in shares:
        left = share * total
        for a, b in pieces:
            if left <= b - a:
                break
            left -= b - a
        times.append(min(a + left, b))
    return times


def face_centre(path, rect, times):
    """(x, y) of the speaker's face inside the panel as 0-1 shares: the median over `times`;
    a high centre when no picture shows a face."""
    seen = [c for c in (_face_at(path, rect, t) for t in times) if c]
    if not seen:
        return 0.5, 0.45
    return tuple(round(float(v), 3) for v in np.median(seen, axis=0))


def _face_at(path, rect, at):
    try:
        from automation.cover_frames import analyse_face
        run = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path),
                              "-frames:v", "1", "-vf", f"crop={rect[2]}:{rect[3]}:{rect[0]}:{rect[1]},format=rgb24",
                              "-f", "rawvideo", "-"], capture_output=True, check=True, timeout=120)
        face = analyse_face(np.frombuffer(run.stdout, np.uint8).reshape(rect[3], rect[2], 3).copy())[0]
        if face:
            return (face[0] + face[2] / 2) / rect[2], (face[1] + face[3] / 2) / rect[3]
    except Exception as exc:  # framing help only: the centre is still a valid punch-in
        log.warning("no face for the punch-in at %.1fs: %s: %s", at, type(exc).__name__, exc)
    return None


def punch_filter(rect, size, centre, tag):
    """Filter text that enlarges `rect` of [tag] by `size` around `centre` -> [tag_z]."""
    x, y, w, h = rect
    zw, zh = int(w / size) // 2 * 2, int(h / size) // 2 * 2
    cx = int(min(max(centre[0] * w - zw / 2, 0), w - zw))
    cy = int(min(max(centre[1] * h - zh / 2, 0), h - zh))
    return (f"[{tag}]split[{tag}_a][{tag}_b];[{tag}_b]crop={zw}:{zh}:{x + cx}:{y + cy},"
            f"scale={w}:{h}:flags=lanczos,setsar=1[{tag}_c];[{tag}_a][{tag}_c]overlay={x}:{y}[{tag}_z]")


def reframed(before, after, join):
    """True when the pictures beside a visible cut read as two shots: the speaker's size really
    changed there, or the stream shows something else. False is a plain jump cut."""
    plain = jump(before, after)
    if plain > SPIKE:
        return True
    if not join.get("centre"):
        return False
    import cv2
    wide, tight = (before, after) if join["grew"] else (after, before)
    h, w = wide.shape
    zw, zh = int(w / PUNCH), int(h / PUNCH)
    x = int(min(max(join["centre"][0] * w - zw / 2, 0), w - zw))
    y = int(min(max(join["centre"][1] * h - zh / 2, 0), h - zh))
    return jump(cv2.resize(wide[y:y + zh, x:x + zw], (w, h)), tight) < plain


def sound_levels(path):
    """dBFS per 10 ms of the file's audio."""
    run = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
                          "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True, timeout=900)
    samples = np.frombuffer(run.stdout, np.int16).astype(np.float64) / 32768
    frames = samples[:len(samples) // 160 * 160].reshape(-1, 160)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-6)


def check(path, joins, *, effects=(), covers=(), source_cuts=(), rect=None, limit=CLEAN_JUMP[1], fps=FPS):
    """Re-read the finished file. {"status": PASS | REVIEW, "problems": [...], "joins": [...]}.

    effects: [(start, end)] output seconds where an overlay moves. covers: output seconds where
    one fully hides the picture, the only place it also hides a join. source_cuts: output seconds
    where the stream itself changed picture. Nothing here holds a clip; the verdict goes
    to the owner's review with the second to look at.
    """
    problems, report = [], []
    levels = sound_levels(path)
    if len(levels) > 50:
        speech = float(np.percentile(levels, 70))
        for name, part in (("starts", levels[:4]), ("ends", levels[-10:-4])):
            # The last 40 ms are codec padding and fade; the 60 ms before them are the ending.
            if float(part.max()) > speech - EDGE_LOUD_DB:
                problems.append(f"clip {name} in the middle of a sound")
    frames = panel_frames(path, rect, fps)
    moves = motion(frames)
    moving = lambda t: any(a - 0.2 <= t <= b + 0.2 for a, b in effects)  # noqa: E731
    hidden = lambda t: any(a <= t <= b for a, b in covers)  # noqa: E731
    previous = None
    for join in joins:
        centre = int(round(join["at"] * fps))
        seen = float(moves[max(1, centre - 1):centre + 2].max()) if centre < len(moves) else 0.0
        how = ("effect on top" if hidden(join["at"]) else "match cut" if join["clean"] else "shot change")
        report.append({**join, "seen": round(seen, 2), "hidden_by": how})
        if how == "match cut" and seen > limit * 1.6:
            problems.append(f"jump cut visible at {join['at']:.1f}s")
        if how == "shot change":
            if seen > limit * 1.6:
                cut = max(range(max(1, centre - 1), min(len(moves), centre + 2)), key=lambda i: moves[i])
                if not reframed(frames[cut - 1], frames[cut], join):
                    problems.append(f"jump cut without a new shot size at {join['at']:.1f}s")
            if previous is not None and join["at"] - previous < MIN_SHOT - 0.05:
                problems.append(f"shot under {MIN_SHOT}s at {previous:.1f}s")
            previous = join["at"]
    planned = [j["at"] for j in joins]
    own = list(source_cuts)
    for index in np.flatnonzero(moves > SPIKE):
        t = index / fps
        if not moving(t) and not any(abs(t - p) <= 0.1 for p in planned + own):
            problems.append(f"unplanned jump at {t:.1f}s")
            own.append(t)
    return {"status": "REVIEW" if problems else "PASS", "problems": problems, "joins": report,
            "stream_cuts": [round(t, 2) for t in source_cuts]}
