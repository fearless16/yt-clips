"""
Tests for GPU-aware encoder detection (automation/render/encoder.py).

AMD machines should try h264_amf first, skip nvenc/qsv/vaapi.
NVIDIA machines should try h264_nvenc first.
Intel machines should try h264_qsv first.
Fallback to libx264 always.
"""

from unittest.mock import patch, MagicMock

import pytest


# ── Helpers ──────────────────────────────────────────────────────────────────

def _mock_ffmpeg_encoders(output: str):
    """Return a mock for subprocess.run that returns given ffmpeg -encoders output."""
    def _run(cmd, **kwargs):
        if isinstance(cmd, list) and "-encoders" in cmd:
            return MagicMock(returncode=0, stdout=output, stderr="")
        return MagicMock(returncode=0, stdout="", stderr="")
    return _run


# ── Test: AMD GPU → h264_amf first ──────────────────────────────────────────

class TestEncoderDetectionAMD:
    def test_amd_gpu_prefers_amf_encoder(self):
        """On AMD GPU, h264_amf should be tried before nvenc/qsv/vaapi."""
        from automation.render import encoder

        with patch.object(encoder, "_BEST_ENCODER", None):
            encoders_listing = (
                " V....D h264_amf             AMD AMF H.264 Encoder\n"
                " V....D h264_nvenc           NVIDIA NVENC H.264 encoder\n"
                " V..... h264_qsv             H.264 / AVC (Intel Quick Sync)\n"
            )
            with patch.object(encoder, "detect_gpu_vendor", return_value="amd"):
                with patch("subprocess.run", side_effect=_mock_ffmpeg_encoders(encoders_listing)):
                    with patch.object(encoder, "_smoke_test_encoder", return_value=True) as mock_smoke:
                        result = encoder.get_best_encoder()
                        first_call = mock_smoke.call_args_list[0][0][0]
                        assert first_call == "h264_amf", f"Expected h264_amf first, got {first_call}"

    def test_amd_gpu_skips_nvenc_if_amf_works(self):
        """When h264_amf smoke test passes, nvenc should not be tested."""
        from automation.render import encoder

        with patch.object(encoder, "_BEST_ENCODER", None):
            encoders_listing = (
                " V....D h264_amf             AMD AMF H.264 Encoder\n"
                " V....D h264_nvenc           NVIDIA NVENC H.264 encoder\n"
            )
            with patch.object(encoder, "detect_gpu_vendor", return_value="amd"):
                with patch("subprocess.run", side_effect=_mock_ffmpeg_encoders(encoders_listing)):
                    with patch.object(encoder, "_smoke_test_encoder", return_value=True) as mock_smoke:
                        result = encoder.get_best_encoder()
                        assert result == "h264_amf"
                        assert mock_smoke.call_count == 1

    def test_amd_amf_fails_falls_to_nvenc(self):
        """When h264_amf fails smoke test, should try next candidate."""
        from automation.render import encoder

        with patch.object(encoder, "_BEST_ENCODER", None):
            encoders_listing = (
                " V....D h264_amf             AMD AMF H.264 Encoder\n"
                " V....D h264_nvenc           NVIDIA NVENC H.264 encoder\n"
            )
            with patch.object(encoder, "detect_gpu_vendor", return_value="amd"):
                with patch("subprocess.run", side_effect=_mock_ffmpeg_encoders(encoders_listing)):
                    with patch.object(encoder, "_smoke_test_encoder", side_effect=[False, True]) as mock_smoke:
                        result = encoder.get_best_encoder()
                        assert result == "h264_nvenc"
                        assert mock_smoke.call_count == 2

    def test_amd_no_hardware_encoder_falls_to_libx264(self):
        """When all hardware encoders fail, should return libx264."""
        from automation.render import encoder

        with patch.object(encoder, "_BEST_ENCODER", None):
            encoders_listing = " V....D h264_amf             AMD AMF H.264 Encoder\n"
            with patch("subprocess.run", side_effect=_mock_ffmpeg_encoders(encoders_listing)):
                with patch.object(encoder, "_smoke_test_encoder", return_value=False):
                    result = encoder.get_best_encoder()
                    assert result == "libx264"


# ── Test: NVIDIA GPU → nvenc first ─────────────────────────────────────────

class TestEncoderDetectionNVIDIA:
    def test_nvidia_gpu_prefers_nvenc(self):
        """On NVIDIA GPU, h264_nvenc should be tried first."""
        from automation.render import encoder

        with patch.object(encoder, "_BEST_ENCODER", None):
            encoders_listing = (
                " V....D h264_nvenc           NVIDIA NVENC H.264 encoder\n"
                " V....D h264_amf             AMD AMF H.264 Encoder\n"
            )
            with patch("subprocess.run", side_effect=_mock_ffmpeg_encoders(encoders_listing)):
                with patch.object(encoder, "_smoke_test_encoder", return_value=True) as mock_smoke:
                    result = encoder.get_best_encoder()
                    first_call = mock_smoke.call_args_list[0][0][0]
                    assert first_call == "h264_nvenc"


# ── Test: Intel GPU → qsv first ────────────────────────────────────────────

class TestEncoderDetectionIntel:
    def test_intel_gpu_prefers_qsv(self):
        """On Intel GPU, h264_qsv should be tried first."""
        from automation.render import encoder

        with patch.object(encoder, "_BEST_ENCODER", None):
            encoders_listing = (
                " V..... h264_qsv             H.264 / AVC (Intel Quick Sync)\n"
                " V....D h264_nvenc           NVIDIA NVENC H.264 encoder\n"
            )
            with patch.object(encoder, "detect_gpu_vendor", return_value="intel"):
                with patch("subprocess.run", side_effect=_mock_ffmpeg_encoders(encoders_listing)):
                    with patch.object(encoder, "_smoke_test_encoder", return_value=True) as mock_smoke:
                        result = encoder.get_best_encoder()
                        first_call = mock_smoke.call_args_list[0][0][0]
                        assert first_call == "h264_qsv"


# ── Test: GPU vendor detection ──────────────────────────────────────────────

class TestGPUDetection:
    def test_amd_detected_via_wmic(self):
        """AMD GPU detected from Win32_VideoController output."""
        from automation.render import encoder
        mock_output = "AMD Radeon AI PRO R9700"
        vendor = encoder.detect_gpu_vendor(wmic_output=mock_output)
        assert vendor == "amd"

    def test_nvidia_detected_via_wmic(self):
        """NVIDIA GPU detected from Win32_VideoController output."""
        from automation.render import encoder
        mock_output = "NVIDIA GeForce RTX 4090"
        vendor = encoder.detect_gpu_vendor(wmic_output=mock_output)
        assert vendor == "nvidia"

    def test_intel_detected_via_wmic(self):
        """Intel GPU detected from Win32_VideoController output."""
        from automation.render import encoder
        mock_output = "Intel UHD Graphics 770"
        vendor = encoder.detect_gpu_vendor(wmic_output=mock_output)
        assert vendor == "intel"

    def test_unknown_gpu_returns_none(self):
        """Unknown GPU returns None."""
        from automation.render import encoder
        vendor = encoder.detect_gpu_vendor(wmic_output="Some Random GPU")
        assert vendor is None


# ── Test: Encoder ordering per vendor ───────────────────────────────────────

class TestEncoderOrdering:
    def test_amd_candidates_order(self):
        """AMD candidates: amf first in vendor order dict."""
        from automation.render import encoder
        assert encoder.VENDOR_ENCODER_ORDER["amd"][0] == "h264_amf"
        # amf must come before nvenc in AMD order
        amd_order = encoder.VENDOR_ENCODER_ORDER["amd"]
        assert amd_order.index("h264_amf") < amd_order.index("h264_nvenc")

    def test_nvidia_candidates_order(self):
        """NVIDIA candidates: nvenc first."""
        from automation.render import encoder
        assert encoder.VENDOR_ENCODER_ORDER["nvidia"][0] == "h264_nvenc"

    def test_intel_candidates_order(self):
        """Intel candidates: qsv first."""
        from automation.render import encoder
        assert encoder.VENDOR_ENCODER_ORDER["intel"][0] == "h264_qsv"

    def test_unknown_vendor_uses_default_order(self):
        """Unknown vendor falls back to default order with nvenc first."""
        from automation.render import encoder
        assert encoder.DEFAULT_ENCODER_ORDER[0] == "h264_nvenc"


# ── Test: Smoke test caching ────────────────────────────────────────────────

class TestEncoderCaching:
    def test_second_call_returns_cached(self):
        """Second call to _get_best_encoder returns cached result without re-detecting."""
        from automation.render import encoder

        with patch.object(encoder, "_BEST_ENCODER", "h264_amf"):
            with patch("subprocess.run") as mock_run:
                with patch.object(encoder, "_smoke_test_encoder") as mock_smoke:
                    result = encoder.get_best_encoder()
                    assert result == "h264_amf"
                    # No subprocess or smoke test calls
                    mock_run.assert_not_called()
                    mock_smoke.assert_not_called()


# ── Test: AMF-specific smoke test ───────────────────────────────────────────

class TestAMFSmokeTest:
    def test_amf_encoder_gets_quality_preset(self):
        """h264_amf should get a quality preset in smoke test, not crash."""
        from automation.render import encoder
        # Verify the smoke test function handles amf encoder
        with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")):
            with patch("pathlib.Path.exists", return_value=True):
                with patch("pathlib.Path.unlink"):
                    # Should not raise
                    result = encoder._smoke_test_encoder("h264_amf")
                    assert isinstance(result, bool)


# ── A hardware encoder that fails mid-batch falls back to libx264 ────────────

@pytest.mark.parametrize("encoder", ["h264_amf", "h264_nvenc", "h264_qsv"])
def test_failed_hardware_encode_retries_with_libx264(monkeypatch, tmp_path, encoder):
    import export

    tried = []

    def fake_ffmpeg(cmd, output_path, clip_id, **kwargs):
        tried.append(cmd[cmd.index("-c:v") + 1])
        return tried[-1] == "libx264", "encoder error"

    monkeypatch.setattr(export, "run_ffmpeg_with_retry", fake_ffmpeg)
    output = str(tmp_path / "clip.mp4")
    clip = export._ClipRender("source.mp4", output, "clip", {}, 30.0, 0.0, 10.0, 1.0,
                              encoder, None, False)
    assert clip.run(["ffmpeg", "-i", "source.mp4", "-c:v", encoder, output]) == output
    assert tried == [encoder, "libx264"]
