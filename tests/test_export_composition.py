import export
import pytest
from utils.config import load_config


@pytest.fixture(autouse=True)
def legacy_composition_mode(monkeypatch):
    # Retain regression coverage for the explicitly supported legacy layout.
    monkeypatch.setitem(load_config()["export"], "reserve_caption_band", False)


def _solo_crop(**crop):
    return {
        "export_strategy": {
            "use_solo_frame": True,
            "active_crop": crop,
        }
    }


def test_scrfd_metrics_survive_strategy_sanitization():
    crop = {
        "x": 640, "y": 0, "width": 607, "height": 1080,
        "face_x": 710, "face_y": 160, "face_w": 500, "face_h": 500,
    }

    assert export.sanitize_strategy(_solo_crop(**crop)["export_strategy"])["active_crop"] == crop


def test_solo_face_crop_fills_vertical_canvas_without_blurred_background():
    graph = export.build_enhance_stack(_solo_crop(
        x=640, y=0, width=607, height=1080,
        face_x=710, face_y=160, face_w=500, face_h=500,
    ), use_logo=False)

    assert "crop=606:1076:641:0" in graph
    assert "force_original_aspect_ratio=increase" not in graph
    assert "gblur=" not in graph
    assert "colorchannelmixer=" not in graph
    assert "scale=1080:1920" in graph


def test_tiny_or_missing_face_metrics_degrade_to_safe_vertical_composition():
    tiny = export.build_enhance_stack(_solo_crop(
        x=100, y=0, width=600, height=1080,
        face_x=300, face_y=200, face_w=2, face_h=2,
    ), use_logo=False)
    missing = export.build_enhance_stack(_solo_crop(
        x=100, y=0, width=600, height=1080,
    ), use_logo=False)

    for graph in (tiny, missing):
        assert "scale=1080:1920" in graph
        assert "crop=600:1066:100:7" in graph
        assert "force_original_aspect_ratio" not in graph
        assert "nan" not in graph.casefold()
        assert "inf" not in graph.casefold()


def test_quality_chain_has_one_mild_sharpen_and_no_aggressive_duplicate(monkeypatch):
    monkeypatch.setitem(load_config()["export"], "denoise_luma_spatial", 0.8)
    monkeypatch.setitem(load_config()["export"], "denoise_chroma_spatial", 0.6)
    monkeypatch.setitem(load_config()["export"], "denoise_luma_temporal", 1.2)
    monkeypatch.setitem(load_config()["export"], "denoise_chroma_temporal", 0.9)
    monkeypatch.setitem(load_config()["export"], "sharpen_amount", 0.25)

    graph = export.build_enhance_stack({}, use_logo=False)

    assert graph.count("unsharp=") == 1
    assert "unsharp=3:3:0.25:3:3:0.0" in graph
    assert "hqdn3d=0.8:0.6:1.2:0.9" in graph
    assert "unsharp=5:5:1.0" not in graph
    assert "deband=" not in graph
    assert "saturation=1.15" not in graph


def test_delivery_quality_uses_square_pixels_and_generation_safe_x264_settings():
    graph = export.build_enhance_stack({}, use_logo=False)

    assert "setsar=1" in graph
    assert load_config()["export"]["crf"] <= 18
    assert load_config()["export"]["encoder_preset"] == "medium"


def test_face_crop_centers_face_and_uses_upper_composition_line_when_possible():
    graph = export.build_enhance_stack(_solo_crop(
        x=200, y=100, width=400, height=1000,
        face_x=350, face_y=400, face_w=100, face_h=120,
    ), use_logo=False)

    assert "crop=400:710:200:187" in graph
    assert "gblur=" not in graph


def test_non_finite_face_metrics_are_rejected_without_crashing():
    strategy = export.sanitize_strategy({
        "use_solo_frame": True,
        "active_crop": {
            "x": 0, "y": 0, "width": 607, "height": 1080,
            "face_x": float("inf"), "face_y": 1,
            "face_w": 100, "face_h": 100,
        },
    })

    assert "face_x" not in strategy["active_crop"]
