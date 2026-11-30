"""Generate synthetic perspective-distorted sample documents for testing and demos."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_synthetic_receipt(width: int = 900, height: int = 1100) -> tuple[np.ndarray, np.ndarray]:
    """Create a realistic tilted receipt on a textured dark desk with subtle shadow.

    Returns:
        Tuple of (scene_bgr, true_corners_tl_tr_br_bl).
    """
    # Create flat crisp receipt
    doc_w, doc_h = 460, 740
    doc = np.full((doc_h, doc_w, 3), 245, dtype=np.uint8)

    # Header & lines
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

    # Dark wooden-like desk background
    rng = np.random.default_rng(42)
    desk = np.full((height, width, 3), (48, 56, 68), dtype=np.uint8)
    noise = rng.integers(-8, 9, size=(height, width, 3), dtype=np.int16)
    desk = np.clip(desk.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Perspective warp the receipt onto the desk
    src_pts = np.array([[0, 0], [doc_w - 1, 0], [doc_w - 1, doc_h - 1], [0, doc_h - 1]], dtype=np.float32)
    dst_pts = np.array(
        [
            [215, 145],
            [690, 205],
            [760, 935],
            [140, 880],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_doc = cv2.warpPerspective(doc, homography, (width, height))

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)

    # Composite with subtle directional lighting gradient across the scene
    scene = np.where(mask[:, :, None] == 255, warped_doc, desk)
    x_grad = np.linspace(0.84, 1.06, width, dtype=np.float32)[None, :, None]
    y_grad = np.linspace(0.92, 1.04, height, dtype=np.float32)[:, None, None]
    scene = np.clip(scene.astype(np.float32) * x_grad * y_grad, 0, 255).astype(np.uint8)

    return scene, dst_pts


def make_synthetic_notes(width: int = 1000, height: int = 800) -> tuple[np.ndarray, np.ndarray]:
    """Create a tilted color notes page on a dark surface."""
    doc_w, doc_h = 620, 440
    doc = np.full((doc_h, doc_w, 3), 248, dtype=np.uint8)

    # Ruled blue lines and colored diagram
    for y in range(95, doc_h - 35, 42):
        cv2.line(doc, (30, y), (doc_w - 30, y), (220, 205, 185), 1)
    cv2.line(doc, (75, 25), (75, doc_h - 25), (170, 170, 235), 2)

    cv2.putText(doc, "CV PIPELINE NOTES", (95, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (30, 60, 140), 2, cv2.LINE_AA)
    cv2.putText(doc, "1. Grayscale + Gaussian Blur", (95, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "2. Canny Edge Detection", (95, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "3. Contour + Poly Approximation", (95, 214), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "4. 4-Point Perspective Warp", (95, 256), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(doc, "5. Adaptive Threshold Scan", (95, 298), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)

    cv2.rectangle(doc, (110, 330), (540, 400), (40, 150, 70), 2)
    cv2.putText(doc, "Homography: dst = H * src", (145, 372), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 130, 60), 2, cv2.LINE_AA)

    surface = np.full((height, width, 3), (38, 45, 52), dtype=np.uint8)
    src_pts = np.array([[0, 0], [doc_w - 1, 0], [doc_w - 1, doc_h - 1], [0, doc_h - 1]], dtype=np.float32)
    dst_pts = np.array(
        [
            [165, 165],
            [860, 110],
            [815, 650],
            [120, 595],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_doc = cv2.warpPerspective(doc, homography, (width, height))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    scene = np.where(mask[:, :, None] == 255, warped_doc, surface)
    return scene, dst_pts


def generate_sample_files(output_dir: Path) -> list[Path]:
    """Write sample images to disk if they don't already exist."""
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = output_dir / "sample_receipt.png"
    notes_path = output_dir / "sample_notes.png"

    receipt, _ = make_synthetic_receipt()
    notes, _ = make_synthetic_notes()

    cv2.imwrite(str(receipt_path), receipt)
    cv2.imwrite(str(notes_path), notes)
    return [receipt_path, notes_path]
