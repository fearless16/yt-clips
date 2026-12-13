
from automation.render.filters import build_enhance_stack
from automation.render.strategy import normalize_speed, sanitize_lighting_filter, sanitize_strategy
from utils.config import load_config

def test_normalize_speed():
    assert normalize_speed(1.5) == 1.5
    assert normalize_speed(5.0) == 4.0   # Cap at 4.0
    assert normalize_speed(0.1) == 0.25  # Floor at 0.25
    assert normalize_speed("invalid") == 1.0
    assert normalize_speed(None) == 1.0

def test_sanitize_lighting_filter():
    assert sanitize_lighting_filter("eq=contrast=1.2") == "eq=contrast=1.2"
    assert sanitize_lighting_filter("curves=vintage") == "curves=vintage"
    assert sanitize_lighting_filter("invalid_filter=1.0") == "" # Not in safe filters
    assert sanitize_lighting_filter("eq=;rm -rf /") == "" # Malicious character check
    assert sanitize_lighting_filter("eq=[box]") == "" # Malicious bracket check

def test_sanitize_strategy():
    raw = {
        "use_solo_frame": True,
        "speed_factor": "1.5",
        "active_crop": {"x": 100, "y": "200", "width": 300, "height": 400},
        "lighting_filter": "eq=contrast=1.1"
    }
    sanitized = sanitize_strategy(raw)
    assert sanitized["use_solo_frame"] is True
    assert sanitized["speed_factor"] == 1.5
    assert sanitized["active_crop"] == {"x": 100, "y": 200, "width": 300, "height": 400}
    assert sanitized["lighting_filter"] == "eq=contrast=1.1"

def test_build_enhance_stack_guest_cam():
    analysis = {
        "export_strategy": {
            "guest_cam_on": True
        }
    }
    # Test guest cam stack structure (contains split=2 and vstack)
    filter_chain = build_enhance_stack(analysis)
    assert "split=2" in filter_chain
    assert "vstack=inputs=2" in filter_chain

def test_build_enhance_stack_screen_share():
    analysis = {
        "export_strategy": {
            "is_screen_share": True
        }
    }
    # Test screen share structure
    filter_chain = build_enhance_stack(analysis)
    assert "scale=" in filter_chain
    assert "force_original_aspect_ratio=increase" in filter_chain

def test_build_enhance_stack_solo_crop(monkeypatch):
    monkeypatch.setitem(load_config()["export"], "reserve_caption_band", False)
    analysis = {
        "export_strategy": {
            "use_solo_frame": True,
            "active_crop": {"x": 150, "y": 250, "width": 320, "height": 480}
        }
    }
    filter_chain = build_enhance_stack(analysis)
    assert "crop=270:480:175:250" in filter_chain
    assert "gblur=" not in filter_chain
    assert "scale=1080:1920" in filter_chain

def test_build_enhance_stack_guest_cam_off():
    analysis = {
        "export_strategy": {
            "guest_cam_off": True,
            "black_panel_side": "right"
        }
    }
    filter_chain = build_enhance_stack(analysis)
    assert "crop=iw/2:ih:0:0" in filter_chain


def test_validate_output_accepts_configured_minimum_short_duration(tmp_path, monkeypatch):
    import json
    from automation.render import media

    output = tmp_path / "short.mp4"
    output.write_bytes(b"x" * (int(load_config()["export"].get("min_output_bytes", 1)) + 1))
    duration = float(load_config()["highlight"].get("min_duration", 8.0))

    class Probe:
        stdout = json.dumps({"format": {"duration": str(duration)}})

    monkeypatch.setattr(media.subprocess, "run", lambda *args, **kwargs: Probe())

    assert media.validate_output(str(output), expected_duration=duration)
