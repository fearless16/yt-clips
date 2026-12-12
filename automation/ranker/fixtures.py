"""Synthetic cover PNGs for the ranker evals and tests. Not used in production.

``synth_cover`` draws a seeded textured "face" and a title with OpenCV, writes a PNG and
returns the keyword arguments ``image_metrics`` needs. Same spec => same pixels.

spec keys (all optional except title/title_box):
  size [w, h] (default 1080x1920), seed, bg [b,g,r], face {"box": [x,y,w,h], "blur_down": f},
  title, title_box [x,y,w,h], fg [b,g,r], title_bg [b,g,r], title_noise (sigma on the title panel),
  upscale, safe_area [x0,y0,x1,y1]
"""

from __future__ import annotations

from pathlib import Path


def synth_cover(spec: dict, out_png: Path) -> dict:
    import cv2
    import numpy as np

    width, height = spec.get("size", [1080, 1920])
    rng = np.random.RandomState(int(spec.get("seed", 7)))
    bg = np.array(spec.get("bg", [60, 50, 40]), dtype=np.float64)
    ramp = np.linspace(0.8, 1.2, height).reshape(-1, 1, 1)
    image = np.clip(bg.reshape(1, 1, 3) * ramp, 0, 255) * np.ones((height, width, 3))
    image = np.clip(image + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)

    face = spec.get("face")
    if face:
        fx, fy, fw, fh = face["box"]
        texture = rng.randint(70, 210, size=(fh, fw, 1)).astype(np.uint8).repeat(3, axis=2)
        texture[..., 2] = np.clip(texture[..., 2].astype(int) + 25, 0, 255)  # warm skin tint
        factor = int(face.get("blur_down", 1))
        if factor > 1:  # simulate a frame upscaled `factor` times: detail is gone
            small = cv2.resize(texture, (max(1, fw // factor), max(1, fh // factor)), interpolation=cv2.INTER_AREA)
            texture = cv2.resize(small, (fw, fh), interpolation=cv2.INTER_LINEAR)
        mask = np.zeros((fh, fw), np.uint8)
        cv2.ellipse(mask, (fw // 2, fh // 2), (fw // 2 - 1, fh // 2 - 1), 0, 0, 360, 255, -1)
        region = image[fy:fy + fh, fx:fx + fw]
        region[mask > 0] = texture[mask > 0]

    tx, ty, tw, th = spec["title_box"]
    title = spec["title"]
    if spec.get("title_bg") is not None:
        panel = np.full((th, tw, 3), spec["title_bg"], dtype=np.float64)
        sigma = float(spec.get("title_noise", 0))
        if sigma:
            panel += rng.normal(0, sigma, panel.shape)
        image[ty:ty + th, tx:tx + tw] = np.clip(panel, 0, 255).astype(np.uint8)
    font = cv2.FONT_HERSHEY_DUPLEX
    (base_w, base_h), _ = cv2.getTextSize(title, font, 1.0, 1)
    scale = min(0.9 * tw / base_w, 0.7 * th / base_h)
    thickness = max(2, int(scale * 2.2))
    (text_w, text_h), _ = cv2.getTextSize(title, font, scale, thickness)
    origin = (tx + (tw - text_w) // 2, ty + (th + text_h) // 2)
    cv2.putText(image, title, origin, font, scale, tuple(int(c) for c in spec.get("fg", [255, 255, 255])),
                thickness, cv2.LINE_AA)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encode failed")
    out_png.write_bytes(buf.tobytes())
    return {
        "png": out_png,
        "face_box": list(face["box"]) if face else None,
        "title": title,
        "title_box": list(spec["title_box"]),
        "safe_area": tuple(spec.get("safe_area", [0, 0, width, height])),
        "upscale": spec.get("upscale", 1.0),
    }
