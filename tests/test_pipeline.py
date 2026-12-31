"""Unit, geometry, and end-to-end tests for the classical CV document scanner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docscanner import (  # noqa: E402
    compute_corner_errors,
    compute_interior_angles,
    compute_polygon_iou,
    enhance_scan,
    export_pdf_bytes,
    four_point_transform,
    four_point_transform_with_homography,
    order_points,
    run_benchmark_suite,
    save_pdf,
    scan_document,
)
from docscanner.samples import (  # noqa: E402
    make_synthetic_cluttered_desk,
    make_synthetic_heavy_shadow,
    make_synthetic_low_contrast,
    make_synthetic_notes,
    make_synthetic_receipt,
    make_synthetic_rotated_42,
    make_synthetic_steep_perspective,
)


def test_order_points_canonical_order() -> None:
    shuffled = np.array([[500, 400], [100, 40], [80, 420], [520, 50]], dtype=np.float32)
    ordered = order_points(shuffled)

    expected = np.array([[100, 40], [520, 50], [500, 400], [80, 420]], dtype=np.float32)
    np.testing.assert_allclose(ordered, expected)


def test_order_points_handles_45_degree_diamond_without_duplicates() -> None:
    diamond = np.array([[300, 500], [500, 300], [100, 300], [300, 100]], dtype=np.float32)
    ordered = order_points(diamond)

    # All four input vertices must remain distinct and strictly clockwise starting from top-left.
    assert len({tuple(p) for p in ordered.tolist()}) == 4
    expected = np.array([[300, 100], [500, 300], [300, 500], [100, 300]], dtype=np.float32)
    np.testing.assert_allclose(ordered, expected)


def test_order_points_rejects_bad_shape_and_non_finite() -> None:
    with pytest.raises(ValueError, match="shape"):
        order_points(np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        order_points(np.array([[0, 0], [1, 0], [1, np.nan], [0, 1]], dtype=np.float32))


def test_four_point_transform_dimensions_and_homography_projection() -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    pts = np.array([[120, 90], [520, 110], [500, 410], [100, 390]], dtype=np.float32)
    warped, H = four_point_transform_with_homography(image, pts)

    assert H.shape == (3, 3)
    h, w = warped.shape[:2]
    dst_expected = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    src_h = np.hstack([order_points(pts).astype(np.float64), np.ones((4, 1), dtype=np.float64)])
    proj = (H @ src_h.T).T
    proj = proj[:, :2] / proj[:, 2:3]
    np.testing.assert_allclose(proj, dst_expected, atol=1e-3)


def test_four_point_transform_aspect_constraint() -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    pts = np.array([[100, 100], [400, 100], [400, 500], [100, 500]], dtype=np.float32)
    warped_a4 = four_point_transform(image, pts, page_aspect="a4")
    h, w = warped_a4.shape[:2]
    assert pytest.approx(w / h, rel=0.02) == 210.0 / 297.0


@pytest.mark.parametrize(
    ("scene_fn", "min_iou", "max_mce"),
    [
        (make_synthetic_receipt, 0.98, 5.0),
        (make_synthetic_notes, 0.98, 5.0),
        (make_synthetic_steep_perspective, 0.98, 5.0),
        (make_synthetic_rotated_42, 0.97, 6.0),
        (make_synthetic_heavy_shadow, 0.98, 5.0),
        (make_synthetic_low_contrast, 0.98, 5.0),
        (make_synthetic_cluttered_desk, 0.98, 5.0),
    ],
)
def test_multicue_detector_accurately_recovers_all_core_scenes(
    scene_fn,
    min_iou: float,
    max_mce: float,
) -> None:
    scene, true_corners = scene_fn()
    result = scan_document(scene, mode="sauvola", auto_canny=True)

    assert not result.used_fallback
    assert result.fallback_reason is None
    assert result.confidence > 0.5
    iou = compute_polygon_iou(result.corners, true_corners, scene.shape[:2])
    mean_err, _ = compute_corner_errors(result.corners, true_corners)
    assert iou >= min_iou
    assert mean_err <= max_mce
    assert result.enhanced.ndim == 2
    assert set(np.unique(result.enhanced)).issubset({0, 255})


def test_isoluminant_warm_desk_rescued_by_lab_chroma_cue() -> None:
    scene, true_corners = make_synthetic_low_contrast()
    baseline = scan_document(scene, mode="sauvola", auto_canny=False)
    multicue = scan_document(scene, mode="sauvola", auto_canny=True)

    assert baseline.used_fallback
    assert not multicue.used_fallback
    assert multicue.detector_cue == "lab_chroma"
    assert compute_polygon_iou(multicue.corners, true_corners, scene.shape[:2]) >= 0.98


def test_manual_corner_override_bypasses_auto_detection() -> None:
    scene, true_corners = make_synthetic_receipt()
    result = scan_document(scene, mode="color", manual_corners=true_corners)

    assert not result.used_fallback
    assert result.detector_cue == "manual"
    assert result.confidence == pytest.approx(1.0)
    np.testing.assert_allclose(result.corners, order_points(true_corners), atol=1e-4)
    assert result.enhanced.ndim == 3


@pytest.mark.parametrize("mode", ["sauvola", "bw", "gray", "color", "original"])
def test_enhance_scan_modes(mode: str) -> None:
    sample = np.full((120, 160, 3), 200, dtype=np.uint8)
    out = enhance_scan(sample, mode=mode)  # type: ignore[arg-type]
    assert out.shape[:2] == (120, 160)


def test_enhance_scan_rejects_invalid_mode() -> None:
    sample = np.full((64, 64, 3), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported"):
        enhance_scan(sample, mode="invalid")  # type: ignore[arg-type]


def test_interior_angles_of_rectangle_are_ninety_degrees() -> None:
    rect = np.array([[10, 10], [210, 10], [210, 110], [10, 110]], dtype=np.float32)
    angles = compute_interior_angles(rect)
    for angle in angles:
        assert angle == pytest.approx(90.0, abs=1e-3)


def test_multipage_pdf_export_bytes_and_file(tmp_path: Path) -> None:
    page_gray = np.full((240, 180), 240, dtype=np.uint8)
    page_bgr = np.full((240, 180, 3), 220, dtype=np.uint8)

    raw_pdf = export_pdf_bytes([page_gray, page_bgr])
    assert raw_pdf.startswith(b"%PDF-")
    assert len(raw_pdf) > 500

    dest = save_pdf([page_gray, page_bgr], tmp_path / "bundle.pdf")
    assert dest.exists()
    assert dest.read_bytes().startswith(b"%PDF-")


def test_benchmark_suite_summary_and_cli_smoke(tmp_path: Path) -> None:
    report = run_benchmark_suite()
    core = report["summary_core_7"]  # type: ignore[index]
    assert core["multicue_scored"]["pass_iou_90"] == 7
    assert core["multicue_scored"]["mean_iou"] > core["baseline_fixed_canny"]["mean_iou"]

    # Smoke-test CLI single scan + PDF + telemetry JSON
    scene, _ = make_synthetic_receipt()
    in_img = tmp_path / "in.png"
    cv2.imwrite(str(in_img), scene)
    out_img = tmp_path / "out.png"
    out_pdf = tmp_path / "out.pdf"
    out_json = tmp_path / "metrics.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "cli.py"),
            str(in_img),
            "-o",
            str(out_img),
            "--mode",
            "sauvola",
            "--pdf",
            str(out_pdf),
            "--json-metrics",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Saved" in proc.stdout
    assert out_img.exists()
    assert out_pdf.exists()
    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(metrics) == 1
    assert metrics[0]["used_fallback"] is False
