r"""Every cut of finished Shorts on one sheet, so a person can judge them in seconds (no rendering).

    .venv\Scripts\python.exe tools/cut_report.py shorts/<id>/<batch>              # a whole batch
    .venv\Scripts\python.exe tools/cut_report.py clip1.mp4 clip2.mp4 --out output/cuts

Per clip: the first and last frame, the two frames each join puts side by side, and the middle
of every effect, with the verdict of `clean_cuts.check` from
`<clip>_finish.json`. Writes <out>/<clip>_cuts.png and prints one line per clip.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from utils.fonts import ARIAL_BOLD

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TILE, ROW = (270, 480), 4


def frame(clip, at):
    from PIL import Image
    run = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(clip),
                          "-frames:v", "1", "-vf", f"scale={TILE[0]}:{TILE[1]}:flags=area,format=rgb24",
                          "-f", "rawvideo", "-"], capture_output=True, check=True, timeout=120)
    if len(run.stdout) < TILE[0] * TILE[1] * 3:
        return Image.new("RGB", TILE, "#402020")
    return Image.frombytes("RGB", TILE, run.stdout[:TILE[0] * TILE[1] * 3])


def moments(evidence, duration):
    """[(seconds, label)] worth looking at."""
    joins = (evidence.get("cut_check") or {}).get("joins") or []
    shots = [(0.0, "START")]
    for join in joins:
        shots += [(join["at"] - 0.05, f"cut {join['at']:.1f}s before"),
                  (join["at"] + 0.02, f"after: {join['hidden_by']}")]
    for effect in evidence.get("effects") or []:
        shots.append((effect["start"] + 0.9, f"{effect['kind']}: {effect['pick']}"[:30]))
    return sorted(shots, key=lambda s: s[0]) + [(duration - 0.07, "END")]


def sheet(clip, evidence, out):
    from PIL import Image, ImageDraw, ImageFont
    shots = moments(evidence, float(evidence.get("duration_after") or evidence.get("duration_before") or 0))
    font = ImageFont.truetype(str(ARIAL_BOLD), 17)
    rows = -(-len(shots) // ROW)
    image = Image.new("RGB", (TILE[0] * ROW, (TILE[1] + 26) * rows), "#111111")
    draw = ImageDraw.Draw(image)
    for i, (at, label) in enumerate(shots):
        x, y = i % ROW * TILE[0], i // ROW * (TILE[1] + 26)
        draw.text((x + 6, y + 3), label, font=font, fill="#ffd21f")
        image.paste(frame(clip, at), (x, y + 26))
    path = Path(out) / f"{clip.stem}_cuts.png"
    image.save(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="clips, or folders of clips")
    parser.add_argument("--out", help="folder for the sheets (default: output/cut_report)")
    args = parser.parse_args()
    out = Path(args.out or ROOT / "output/cut_report")
    out.mkdir(parents=True, exist_ok=True)
    clips = [c for p in map(Path, args.paths) for c in (sorted(p.glob("*.mp4")) if p.is_dir() else [p])]
    review = 0
    for clip in clips:
        source = clip.with_name(f"{clip.stem}_finish.json")
        if not source.exists():
            print(f"{clip.name:<14} NO EVIDENCE  {source.name} is missing")
            continue
        evidence = json.loads(source.read_text(encoding="utf-8"))
        verdict = evidence.get("cut_check")
        if not verdict:
            print(f"{clip.name:<14} NO CHECK     made before the cut check, or the finish failed: "
                  f"{evidence.get('error') or evidence.get('status')}")
            continue
        review += verdict["status"] != "PASS"
        how = [j["hidden_by"] for j in verdict.get("joins", [])]
        print(f"{clip.name:<14} {verdict['status']:<7} {len(how)} cuts {how or ''} "
              f"{'; '.join(verdict['problems'])}  -> {sheet(clip, evidence, out)}")
    print(f"{review} of {len(clips)} clips need a look")


if __name__ == "__main__":
    main()
