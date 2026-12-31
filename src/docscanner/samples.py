"""Deterministic synthetic perspective-distorted documents for testing and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .pipeline import order_points


@dataclass(frozen=True)
class SyntheticSceneSpec:
    """Metadata and generator for a controlled ground-truth benchmark scene."""

    scene_id: str
    label: str
    category: str
    description: str
    generator: Callable[[], tuple[np.ndarray, np.ndarray]]


def _render_receipt_sheet() -> np.ndarray:
    doc_w, doc_h = 460, 740
    doc = np.full((doc_h, doc_w, 3), 245, dtype=np.uint8)

    cv2.putText(doc, "CORNER CAFE", (95, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 3, cv2.LINE_AA)
    cv2.putText(doc, "128 VISION AVE, SUITE 4", (95, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (70, 70, 70), 1, cv2.LINE_AA)
    cv2.line(doc, (35, 132), (doc_w - 35, 132), (60, 60, 60), 2)

    items = [
        ("Espresso Double", "$4.50"),
        ("Almond Croissant", "$5.25"),
        ("Matcha Oat Latte", "$6.00"),
        ("Avocado Toast", "$11.50"),
        ("Sparkling Water", "$2.75"),
    ]
    y = 185
    for name, price in items:
        cv2.putText(doc, name, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 35, 35), 2, cv2.LINE_AA)
        cv2.putText(doc, price, (doc_w - 115, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 35, 35), 2, cv2.LINE_AA)
        y += 55

    cv2.line(doc, (35, 480), (doc_w - 35, 480), (60, 60, 60), 2)
    cv2.putText(doc, "SUBTOTAL", (40, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "$30.00", (doc_w - 125, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "TOTAL", (40, 585), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.putText(doc, "$32.40", (doc_w - 135, 585), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.rectangle(doc, (40, 635), (doc_w - 40, 695), (40, 110, 200), 2)
    cv2.putText(doc, "THANK YOU FOR VISITING!", (82, 673), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (40, 110, 200), 2, cv2.LINE_AA)
    return doc


def _render_notes_sheet() -> np.ndarray:
    doc_w, doc_h = 620, 440
    doc = np.full((doc_h, doc_w, 3), 248, dtype=np.uint8)

    for y in range(95, doc_h - 35, 42):
        cv2.line(doc, (30, y), (doc_w - 30, y), (220, 205, 185), 1)
    cv2.line(doc, (75, 25), (75, doc_h - 25), (170, 170, 235), 2)

    cv2.putText(doc, "CV PIPELINE NOTES", (95, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (30, 60, 140), 2, cv2.LINE_AA)
    cv2.putText(doc, "1. Grayscale + Morph Close", (95, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "2. Auto-Canny + Multi-Cue Mask", (95, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "3. Scored Quad Approximation", (95, 214), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "4. 4-Point Projective Warp", (95, 256), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "5. Sauvola Local Thresholding", (95, 298), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)

    cv2.rectangle(doc, (110, 330), (540, 400), (40, 150, 70), 2)
    cv2.putText(doc, "Homography: x' ~ H * x", (165, 372), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 130, 60), 2, cv2.LINE_AA)
    return doc


def _render_academic_sheet() -> np.ndarray:
    doc_w, doc_h = 560, 760
    doc = np.full((doc_h, doc_w, 3), 244, dtype=np.uint8)

    cv2.putText(doc, "CSC 811 - PROJECTIVE GEOMETRY", (42, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (25, 28, 34), 2, cv2.LINE_AA)
    cv2.line(doc, (42, 82), (doc_w - 42, 82), (45, 75, 130), 2)
    lines = [
        "1. Planar Homography (DLT)",
        "   Four non-collinear point pairs fix H up to scale.",
        "   x' = (h11*x + h12*y + h13) / (h31*x + h32*y + 1)",
        "",
        "2. Sauvola Local Binarization",
        "   T(x,y) = mu(x,y) * [1 + k * (sigma(x,y)/R - 1)]",
        "   Suppresses paper margin noise under cast shadows.",
        "",
        "3. Experimental Protocol",
        "   Measure corner error (px), quad IoU, and fallback",
        "   rate across lighting and geometry stress tests.",
    ]
    y = 134
    for text in lines:
        if text:
            weight = 2 if text[0].isdigit() else 1
            scale = 0.56 if text[0].isdigit() else 0.50
            cv2.putText(doc, text, (42, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (35, 35, 38), weight, cv2.LINE_AA)
        y += 38

    cv2.rectangle(doc, (44, 575), (doc_w - 44, 700), (140, 82, 32), 2)
    cv2.putText(doc, "FIG 1. MULTI-CUE QUAD SCORING", (76, 618), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (140, 82, 32), 2, cv2.LINE_AA)
    cv2.putText(doc, "Edge support + Area + Angle regularity + Solidity", (66, 662), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (55, 55, 58), 1, cv2.LINE_AA)
    return doc


def _composite_warped_doc(
    doc: np.ndarray,
    background: np.ndarray,
    dst_pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = background.shape[:2]
    doc_h, doc_w = doc.shape[:2]
    src_pts = np.array([[0, 0], [doc_w - 1, 0], [doc_w - 1, doc_h - 1], [0, doc_h - 1]], dtype=np.float32)
    ordered_dst = order_points(dst_pts)
    homography = cv2.getPerspectiveTransform(src_pts, ordered_dst)
    warped_doc = cv2.warpPerspective(doc, homography, (width, height), flags=cv2.INTER_LINEAR)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, ordered_dst.astype(np.int32), 255)
    scene = np.where(mask[:, :, None] == 255, warped_doc, background)
    return scene, ordered_dst


def make_synthetic_receipt(width: int = 900, height: int = 1100) -> tuple[np.ndarray, np.ndarray]:
    """Create a realistic tilted receipt on a textured dark desk with mild directional light."""
    doc = _render_receipt_sheet()
    rng = np.random.default_rng(42)
    desk = np.full((height, width, 3), (48, 56, 68), dtype=np.uint8)
    noise = rng.integers(-8, 9, size=(height, width, 3), dtype=np.int16)
    desk = np.clip(desk.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    dst_pts = np.array([[215, 145], [690, 205], [760, 935], [140, 880]], dtype=np.float32)
    scene, ordered = _composite_warped_doc(doc, desk, dst_pts)

    x_grad = np.linspace(0.84, 1.06, width, dtype=np.float32)[None, :, None]
    y_grad = np.linspace(0.92, 1.04, height, dtype=np.float32)[:, None, None]
    scene = np.clip(scene.astype(np.float32) * x_grad * y_grad, 0, 255).astype(np.uint8)
    return scene, ordered


def make_synthetic_notes(width: int = 1000, height: int = 800) -> tuple[np.ndarray, np.ndarray]:
    """Create a tilted color notes page on a dark slate surface."""
    doc = _render_notes_sheet()
    surface = np.full((height, width, 3), (38, 45, 52), dtype=np.uint8)
    dst_pts = np.array([[165, 165], [860, 110], [815, 650], [120, 595]], dtype=np.float32)
    return _composite_warped_doc(doc, surface, dst_pts)


def make_synthetic_heavy_shadow(width: int = 920, height: int = 1080) -> tuple[np.ndarray, np.ndarray]:
    """Create an angled academic sheet bisected by a sharp 50% cast shadow with realistic sensor grain."""
    doc = _render_academic_sheet()
    rng = np.random.default_rng(107)
    desk = np.full((height, width, 3), (44, 62, 84), dtype=np.uint8)
    noise = rng.integers(-6, 7, size=(height, width, 3), dtype=np.int16)
    desk = np.clip(desk.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    dst_pts = np.array([[185, 130], [745, 170], [785, 945], [140, 905]], dtype=np.float32)
    scene, ordered = _composite_warped_doc(doc, desk, dst_pts)

    # Diagonal cast shadow with penumbra across bottom-right half plus realistic camera ISO grain.
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    signed_dist = (xx * 0.72 + yy * 0.69) - (width * 0.44 + height * 0.36)
    shadow_alpha = 1.0 / (1.0 + np.exp(-signed_dist / 12.0))
    atten = (1.0 - 0.50 * shadow_alpha)[:, :, None]
    sensor_noise = rng.normal(0.0, 5.5, size=(height, width, 3)).astype(np.float32)
    scene = np.clip(scene.astype(np.float32) * atten + sensor_noise, 0, 255).astype(np.uint8)
    return scene, ordered


def make_synthetic_rotated_42(width: int = 960, height: int = 960) -> tuple[np.ndarray, np.ndarray]:
    """Create a near-45-degree rotated sheet testing corner-ordering invariance."""
    doc = _render_notes_sheet()
    desk = np.full((height, width, 3), (42, 46, 54), dtype=np.uint8)

    center = np.array([width * 0.5, height * 0.5], dtype=np.float32)
    angle_rad = np.deg2rad(42.0)
    rot = np.array(
        [[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]],
        dtype=np.float32,
    )
    half_w, half_h = 275.0, 200.0
    local = np.array([[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]], dtype=np.float32)
    dst_pts = (local @ rot.T) + center
    return _composite_warped_doc(doc, desk, dst_pts)


def make_synthetic_low_contrast(width: int = 920, height: int = 1080) -> tuple[np.ndarray, np.ndarray]:
    """Create off-white paper on an isoluminant warm desk (invisible to grayscale Canny, visible in Lab chroma)."""
    doc = _render_academic_sheet()
    rng = np.random.default_rng(209)
    # Isoluminant warm cream-gold desk (BGR): Y ~= 244 matching paper luminance, distinct Lab b-channel chroma.
    desk = np.full((height, width, 3), (186, 252, 255), dtype=np.uint8)
    grain = np.sin(np.linspace(0, 48, height, dtype=np.float32))[:, None, None] * 2.0
    noise = rng.integers(-3, 4, size=(height, width, 3), dtype=np.int16)
    desk = np.clip(desk.astype(np.float32) + grain + noise, 0, 255).astype(np.uint8)

    dst_pts = np.array([[195, 145], [735, 175], [770, 935], [155, 910]], dtype=np.float32)
    return _composite_warped_doc(doc, desk, dst_pts)


def make_synthetic_cluttered_desk(width: int = 1020, height: int = 980) -> tuple[np.ndarray, np.ndarray]:
    """Create a tilted document surrounded by desk clutter (stripes, notebook corner, pen bar)."""
    doc = _render_receipt_sheet()
    rng = np.random.default_rng(311)
    desk = np.full((height, width, 3), (52, 58, 66), dtype=np.uint8)
    noise = rng.integers(-10, 11, size=(height, width, 3), dtype=np.int16)
    desk = np.clip(desk.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Distractor desk geometry away from the page boundary
    for x in range(20, width, 64):
        cv2.line(desk, (x, 0), (x, height), (64, 70, 78), 1)
    cv2.rectangle(desk, (24, 30), (150, 220), (96, 110, 128), -1)
    cv2.rectangle(desk, (830, 620), (990, 930), (76, 94, 112), -1)
    cv2.line(desk, (855, 80), (965, 420), (135, 130, 122), 14)
    cv2.circle(desk, (115, 790), 58, (82, 88, 96), 4)

    dst_pts = np.array([[255, 125], [730, 165], [775, 875], [205, 835]], dtype=np.float32)
    return _composite_warped_doc(doc, desk, dst_pts)


def make_synthetic_steep_perspective(width: int = 980, height: int = 920) -> tuple[np.ndarray, np.ndarray]:
    """Create a document captured from a steep oblique angle with strong trapezoidal foreshortening."""
    doc = _render_academic_sheet()
    desk = np.full((height, width, 3), (40, 48, 56), dtype=np.uint8)
    dst_pts = np.array([[285, 170], [695, 180], [860, 790], [115, 780]], dtype=np.float32)
    return _composite_warped_doc(doc, desk, dst_pts)


def make_synthetic_white_on_white(width: int = 900, height: int = 1040) -> tuple[np.ndarray, np.ndarray]:
    """Failure-mode stress test: pale paper on a nearly identical neutral white desk."""
    doc = _render_academic_sheet()
    rng = np.random.default_rng(419)
    desk = np.full((height, width, 3), (239, 240, 241), dtype=np.uint8)
    noise = rng.integers(-3, 4, size=(height, width, 3), dtype=np.int16)
    desk = np.clip(desk.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    dst_pts = np.array([[185, 140], [720, 165], [750, 900], [150, 885]], dtype=np.float32)
    scene, ordered = _composite_warped_doc(doc, desk, dst_pts)
    # Soft blur simulates low-contrast diffused lighting that erases faint paper-edge shadows.
    scene = cv2.GaussianBlur(scene, (5, 5), 1.1)
    return scene, ordered


BENCHMARK_SCENES: tuple[SyntheticSceneSpec, ...] = (
    SyntheticSceneSpec(
        scene_id="clean_receipt",
        label="Tilted Receipt (Baseline)",
        category="Standard",
        description="Receipt on dark textured desk with mild directional illumination.",
        generator=make_synthetic_receipt,
    ),
    SyntheticSceneSpec(
        scene_id="notes_color",
        label="Color Notes Page",
        category="Standard",
        description="Ruled page with colored ink annotations on dark slate.",
        generator=make_synthetic_notes,
    ),
    SyntheticSceneSpec(
        scene_id="steep_perspective",
        label="Steep Oblique Keystone",
        category="Geometry",
        description="Strong trapezoidal foreshortening from a low viewing angle.",
        generator=make_synthetic_steep_perspective,
    ),
    SyntheticSceneSpec(
        scene_id="rotated_42deg",
        label="42-Degree Rotated Sheet",
        category="Geometry",
        description="Near-45-degree rotation testing centroid-angle corner ordering.",
        generator=make_synthetic_rotated_42,
    ),
    SyntheticSceneSpec(
        scene_id="heavy_cast_shadow",
        label="Heavy Cast Shadow (50%)",
        category="Illumination",
        description="Sharp diagonal shadow bisecting the sheet across the foreground.",
        generator=make_synthetic_heavy_shadow,
    ),
    SyntheticSceneSpec(
        scene_id="low_contrast_desk",
        label="Low-Contrast Warm Desk",
        category="Illumination",
        description="Off-white paper on warm light-wood desk separated mainly by chroma.",
        generator=make_synthetic_low_contrast,
    ),
    SyntheticSceneSpec(
        scene_id="cluttered_desk",
        label="Cluttered Desk Surface",
        category="Background",
        description="Target sheet surrounded by grid lines, blocks, and stray desk objects.",
        generator=make_synthetic_cluttered_desk,
    ),
    SyntheticSceneSpec(
        scene_id="white_on_white_stress",
        label="White-on-White (Stress / Limit)",
        category="Failure Mode",
        description="Near-zero luminance and chroma contrast under soft blur; documents classical CV limit.",
        generator=make_synthetic_white_on_white,
    ),
)


def generate_sample_files(output_dir: Path) -> list[Path]:
    """Write representative synthetic sample images to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        ("sample_receipt.png", make_synthetic_receipt),
        ("sample_notes.png", make_synthetic_notes),
        ("sample_shadow.png", make_synthetic_heavy_shadow),
        ("sample_low_contrast.png", make_synthetic_low_contrast),
    ]
    written: list[Path] = []
    for filename, fn in outputs:
        img, _ = fn()
        path = output_dir / filename
        cv2.imwrite(str(path), img)
        written.append(path)
    return written
