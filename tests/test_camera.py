"""Unit tests for live camera source parsing and focus-gated stability tracking."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docscanner.camera import (  # noqa: E402
    CornerStabilityTracker,
    draw_stability_hud,
    parse_camera_source,
)


def test_parse_camera_source_indices_and_urls() -> None:
    assert parse_camera_source("0") == 0
    assert parse_camera_source(" 2 ") == 2
    assert parse_camera_source(1) == 1
    assert parse_camera_source("http://192.168.0.100:8080/video") == "http://192.168.0.100:8080/video"

    with pytest.raises(ValueError):
        parse_camera_source("")
    with pytest.raises(ValueError):
        parse_camera_source(-1)


def test_stability_tracker_locks_after_required_steady_frames() -> None:
    tracker = CornerStabilityTracker(required_frames=3, max_shift_px=15.0, ema_alpha=0.5)
    base = np.array([[100, 100], [400, 100], [400, 500], [100, 500]], dtype=np.float32)

    s1 = tracker.update(base, used_fallback=False)
    assert s1.stable_frames == 1
    assert not s1.is_locked

    s2 = tracker.update(base + 3.0, used_fallback=False)
    assert s2.stable_frames == 2
    assert not s2.is_locked
    assert s2.smoothed_corners is not None
    np.testing.assert_allclose(s2.smoothed_corners, base + 1.5, atol=1e-4)

    s3 = tracker.update(base + 4.0, used_fallback=False)
    assert s3.stable_frames == 3
    assert s3.is_locked
    assert s3.progress == pytest.approx(1.0)


def test_stability_tracker_gates_lock_on_focus_sharpness() -> None:
    tracker = CornerStabilityTracker(required_frames=2, max_shift_px=15.0, min_sharpness=50.0)
    quad = np.array([[100, 100], [400, 100], [400, 500], [100, 500]], dtype=np.float32)

    tracker.update(quad, used_fallback=False, sharpness_var=20.0)
    blurry = tracker.update(quad, used_fallback=False, sharpness_var=22.0)
    assert blurry.stable_frames == 2
    assert not blurry.is_sharp_enough
    assert not blurry.is_locked

    sharp = tracker.update(quad, used_fallback=False, sharpness_var=85.0)
    assert sharp.is_sharp_enough
    assert sharp.is_locked


def test_stability_tracker_resets_on_large_motion_or_fallback() -> None:
    tracker = CornerStabilityTracker(required_frames=3, max_shift_px=10.0)
    base = np.array([[100, 100], [400, 100], [400, 500], [100, 500]], dtype=np.float32)

    tracker.update(base, used_fallback=False)
    tracker.update(base + 2.0, used_fallback=False)

    jumped = tracker.update(base + 80.0, used_fallback=False)
    assert jumped.stable_frames == 1
    assert not jumped.is_locked

    lost = tracker.update(base + 80.0, used_fallback=True)
    assert not lost.is_valid_quad
    assert lost.stable_frames == 0
    assert lost.smoothed_corners is None


def test_draw_stability_hud_preserves_shape() -> None:
    tracker = CornerStabilityTracker(required_frames=2, max_shift_px=15.0, min_sharpness=30.0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    quad = np.array([[50, 50], [300, 50], [300, 400], [50, 400]], dtype=np.float32)

    s_search = tracker.update(None, used_fallback=True, sharpness_var=0.0)
    s_progress = tracker.update(quad, used_fallback=False, sharpness_var=15.0)
    s_locked = tracker.update(quad, used_fallback=False, sharpness_var=75.0)

    for status in (s_search, s_progress, s_locked):
        rendered = draw_stability_hud(frame, status, mode_label="sauvola", latency_ms=24.5)
        assert rendered.shape == frame.shape
        assert rendered.dtype == np.uint8
