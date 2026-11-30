"""Unit tests for the classical CV document scanner pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docscanner import (  # noqa: E402
    enhance_scan,
    four_point_transform,
    order_points,
    scan_document,
)
from docscanner.samples import make_synthetic_notes, make_synthetic_receipt  # noqa: E402


def test_order_points_canonical_order() -> None:
    shuffled = np.array([[500, 400], [100, 40], [80, 420], [520, 50]], dtype=np.float32)
    ordered = order_points(shuffled)

    expected = np.array([[100, 40], [520, 50], [500, 400], [80, 420]], dtype=np.float32)
    np.testing.assert_allclose(ordered, expected)


def test_order_points_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        order_points(np.zeros((3, 2), dtype=np.float32))


def test_four_point_transform_dimensions() -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    pts = np.array([[100, 100], [500, 100], [500, 400], [100, 400]], dtype=np.float32)
    warped = four_point_transform(image, pts)
    assert warped.shape == (300, 400, 3)


def test_scan_synthetic_receipt_detects_corners_accurately() -> None:
    scene, true_corners = make_synthetic_receipt()
    result = scan_document(scene, mode="bw")

    assert not result.used_fallback
    assert result.fallback_reason is None
    # Detected corners should stay within a tight tolerance of the true quad.
    max_error = np.max(np.abs(result.corners - true_corners))
    assert max_error < 20.0
    assert result.enhanced.ndim == 2
    assert set(np.unique(result.enhanced)).issubset({0, 255})


def test_scan_synthetic_notes_color_mode() -> None:
    scene, true_corners = make_synthetic_notes()
    result = scan_document(scene, mode="color")

    assert not result.used_fallback
    max_error = np.max(np.abs(result.corners - true_corners))
    assert max_error < 20.0
    assert result.enhanced.ndim == 3


@pytest.mark.parametrize("mode", ["bw", "gray", "color", "original"])
def test_enhance_scan_modes(mode: str) -> None:
    sample = np.full((120, 160, 3), 200, dtype=np.uint8)
    out = enhance_scan(sample, mode=mode)  # type: ignore[arg-type]
    assert out.shape[:2] == (120, 160)
