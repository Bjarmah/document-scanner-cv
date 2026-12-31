"""Core classical computer vision pipeline for perspective document scanning."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np
from PIL import Image

EnhanceMode = Literal["sauvola", "bw", "gray", "color", "original"]
PageAspect = Literal["auto", "a4", "letter", "receipt"]

_PAGE_ASPECT_RATIOS: dict[str, float] = {
    "a4": 210.0 / 297.0,
    "letter": 8.5 / 11.0,
    "receipt": 80.0 / 150.0,
}


@dataclass
class GeometryDiagnostics:
    """Projective and metric summary of the detected quadrilateral and homography."""

    homography: np.ndarray  # (3, 3) float64 matrix mapping src -> dst
    condition_number: float
    area_ratio: float
    interior_angles_deg: tuple[float, float, float, float]
    side_lengths_px: tuple[float, float, float, float]  # top, right, bottom, left
    foreshortening_x: float  # min(top, bottom) / max(top, bottom)
    foreshortening_y: float  # min(left, right) / max(left, right)
    output_size: tuple[int, int]  # (width, height)


@dataclass
class DetectionResult:
    """Result of document quadrilateral localization and intermediate cue maps."""

    corners: np.ndarray  # (4, 2) float32 in original image coords: [TL, TR, BR, BL]
    resized: np.ndarray
    gray: np.ndarray
    text_suppressed: np.ndarray
    edges: np.ndarray
    contour_overlay: np.ndarray
    used_fallback: bool
    fallback_reason: str | None
    detector_cue: str
    confidence: float
    candidate_count: int
    canny_thresholds: tuple[int, int]


@dataclass
class ScanResult:
    """Container for the final scan, intermediate stages, and diagnostic telemetry."""

    original: np.ndarray
    resized: np.ndarray
    gray: np.ndarray
    text_suppressed: np.ndarray
    edges: np.ndarray
    contour_overlay: np.ndarray
    warped: np.ndarray
    enhanced: np.ndarray
    corners: np.ndarray  # (4, 2) float32 in original image coords: [TL, TR, BR, BL]
    used_fallback: bool
    fallback_reason: str | None
    detector_cue: str
    confidence: float
    candidate_count: int
    canny_thresholds: tuple[int, int]
    geometry: GeometryDiagnostics
    sharpness_var: float
    timings_ms: dict[str, float]


@dataclass
class _CandidateQuad:
    corners: np.ndarray
    cue: str
    score: float


def _ensure_odd(value: int, minimum: int = 3) -> int:
    """Return an odd integer >= minimum (required by OpenCV kernel sizes)."""
    val = max(minimum, int(value))
    return val if val % 2 == 1 else val + 1


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order four 2D points canonically as [TL, TR, BR, BL] for any rotation.

    Sorts vertices strictly clockwise around their centroid using atan2 (avoiding
    the x+y / y-x duplicate-vertex collapse near 45-degree rotations), then
    rotates the cycle so index 0 is the top-left vertex.
    """
    pts_arr = np.asarray(pts, dtype=np.float32)
    if pts_arr.shape != (4, 2):
        raise ValueError(f"Expected points of shape (4, 2), got {pts_arr.shape}")
    if not np.all(np.isfinite(pts_arr)):
        raise ValueError("Corner coordinates must be finite.")

    centroid = pts_arr.mean(axis=0)
    angles = np.arctan2(pts_arr[:, 1] - centroid[1], pts_arr[:, 0] - centroid[0])
    # In image coordinates (+x right, +y down), increasing atan2 is clockwise.
    cyclic = pts_arr[np.argsort(angles)]

    # Verify positive shoelace area (clockwise in image coords); flip if inverted.
    x = cyclic[:, 0]
    y = cyclic[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area < 0:
        cyclic = cyclic[::-1]

    # Pick top-left as smallest (x + y), breaking ties deterministically by y, then x.
    keys = [(float(p[0] + p[1]), float(p[1]), float(p[0])) for p in cyclic]
    tl_idx = int(min(range(4), key=lambda i: keys[i]))
    ordered = np.roll(cyclic, -tl_idx, axis=0)
    return ordered.astype(np.float32)


def compute_interior_angles(corners: np.ndarray) -> tuple[float, float, float, float]:
    """Compute interior angles in degrees at [TL, TR, BR, BL]."""
    pts = order_points(corners).astype(np.float64)
    angles: list[float] = []
    for i in range(4):
        prev_pt = pts[(i - 1) % 4]
        curr_pt = pts[i]
        next_pt = pts[(i + 1) % 4]
        v1 = prev_pt - curr_pt
        v2 = next_pt - curr_pt
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-9:
            angles.append(0.0)
            continue
        cos_theta = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cos_theta))))
    return (angles[0], angles[1], angles[2], angles[3])


def compute_sharpness(image: np.ndarray) -> float:
    """Estimate focus sharpness via variance of the 3x3 Laplacian response."""
    if image is None or image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_auto_canny_thresholds(gray: np.ndarray, *, low_ratio: float = 0.42) -> tuple[int, int]:
    """Derive adaptive Canny hysteresis bounds from Sobel gradient magnitude statistics."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    nonzero = mag[mag > 2.0]
    if nonzero.size == 0:
        return (30, 90)
    high = int(np.clip(np.percentile(nonzero, 88) * 0.72, 22, 185))
    low = int(np.clip(round(high * low_ratio), 10, max(12, high - 10)))
    return (low, high)


def compute_output_dimensions(
    pts: np.ndarray,
    *,
    page_aspect: PageAspect = "auto",
) -> tuple[int, int]:
    """Compute rectified output (width, height) from ordered source corners."""
    rect = order_points(pts)
    tl, tr, br, bl = rect

    width_bottom = float(np.linalg.norm(br - bl))
    width_top = float(np.linalg.norm(tr - tl))
    max_width = max(1, int(round(max(width_bottom, width_top))))

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = max(1, int(round(max(height_right, height_left))))

    if page_aspect != "auto":
        ratio = _PAGE_ASPECT_RATIOS[page_aspect]
        if max_width > max_height:
            ratio = 1.0 / ratio
        max_width = max(1, int(round(max_height * ratio)))

    return max_width, max_height


def four_point_transform_with_homography(
    image: np.ndarray,
    pts: np.ndarray,
    *,
    page_aspect: PageAspect = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Warp a quadrilateral into a flat top-down rectangle and return (warped, H)."""
    rect = order_points(pts)
    max_width, max_height = compute_output_dimensions(rect, page_aspect=page_aspect)

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (max_width, max_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, matrix.astype(np.float64)


def four_point_transform(
    image: np.ndarray,
    pts: np.ndarray,
    *,
    page_aspect: PageAspect = "auto",
) -> np.ndarray:
    """Warp a quadrilateral region of an image into a top-down rectangular view."""
    warped, _ = four_point_transform_with_homography(image, pts, page_aspect=page_aspect)
    return warped


def _resize_to_height(image: np.ndarray, target_height: int) -> tuple[np.ndarray, float]:
    """Resize image so height <= target_height while keeping aspect ratio."""
    orig_h, orig_w = image.shape[:2]
    if orig_h <= target_height:
        return image.copy(), 1.0

    ratio = orig_h / float(target_height)
    new_w = max(1, int(round(orig_w / ratio)))
    resized = cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_AREA)
    return resized, ratio


def _draw_contour_overlay(
    resized: np.ndarray,
    corners_resized: np.ndarray,
    used_fallback: bool,
) -> np.ndarray:
    """Render detected document boundary and labeled corners onto a copy of resized."""
    overlay = resized.copy()
    ordered = order_points(corners_resized)
    poly = ordered.astype(np.int32).reshape((-1, 1, 2))

    # Restrained drafting colors (BGR): warm ochre for locked quad, amber-red for fallback.
    line_color = (43, 130, 217) if not used_fallback else (52, 82, 210)
    fill_layer = overlay.copy()
    cv2.fillConvexPoly(fill_layer, poly, line_color)
    cv2.addWeighted(fill_layer, 0.10, overlay, 0.90, 0, overlay)
    cv2.polylines(overlay, [poly], isClosed=True, color=line_color, thickness=2, lineType=cv2.LINE_AA)

    h, w = overlay.shape[:2]
    centroid = ordered.mean(axis=0)
    labels = ("TL", "TR", "BR", "BL")
    for label, (x, y) in zip(labels, ordered):
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(overlay, (cx, cy), 6, (248, 246, 242), -1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), 4, line_color, -1, cv2.LINE_AA)
        # Push corner labels outward from the quad center so they never cover paper edges.
        dx = -28 if x < centroid[0] else 10
        dy = -10 if y < centroid[1] else 18
        tx = min(max(6, cx + dx), max(6, w - 30))
        ty = min(max(16, cy + dy), max(16, h - 6))
        cv2.putText(
            overlay,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (20, 20, 20),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (248, 246, 242),
            1,
            cv2.LINE_AA,
        )

    return overlay


def _perimeter_edge_support(quad: np.ndarray, dilated_grad: np.ndarray, thresh: float) -> tuple[float, float]:
    """Measure fraction of each quad side aligned with strong local image gradients."""
    h, w = dilated_grad.shape[:2]
    side_scores: list[float] = []

    for i in range(4):
        p0 = quad[i]
        p1 = quad[(i + 1) % 4]
        t = np.linspace(0.08, 0.92, 36, dtype=np.float32)
        xs = np.clip(np.round(p0[0] + (p1[0] - p0[0]) * t).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(p0[1] + (p1[1] - p0[1]) * t).astype(np.int32), 0, h - 1)
        vals = dilated_grad[ys, xs]
        side_scores.append(float(np.mean(vals >= thresh)))

    return float(np.mean(side_scores)), float(np.min(side_scores))


def _score_quad(
    quad: np.ndarray,
    contour_area: float,
    img_shape: tuple[int, int],
    dilated_grad: np.ndarray,
    grad_thresh: float,
    min_area_ratio: float,
    max_area_ratio: float = 0.97,
) -> float | None:
    """Validate and score a candidate quadrilateral in [0, 1]. Returns None if invalid."""
    h, w = img_shape
    img_area = float(h * w)
    ordered = order_points(quad)
    quad_area = float(cv2.contourArea(ordered.astype(np.float32)))
    area_ratio = quad_area / img_area

    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return None

    # Reject polygons hugging all four frame borders (spurious image-frame contours).
    margin = 4.0
    border_touches = int(
        np.sum(
            (ordered[:, 0] <= margin)
            | (ordered[:, 0] >= w - 1 - margin)
            | (ordered[:, 1] <= margin)
            | (ordered[:, 1] >= h - 1 - margin)
        )
    )
    if border_touches >= 4 and area_ratio > 0.90:
        return None

    angles = compute_interior_angles(ordered)
    if min(angles) < 35.0 or max(angles) > 145.0:
        return None

    mean_edge, min_edge = _perimeter_edge_support(ordered, dilated_grad, grad_thresh)
    if min_edge < 0.20:
        return None

    edge_term = 0.65 * mean_edge + 0.35 * min_edge
    area_term = float(np.clip(area_ratio / 0.65, 0.0, 1.0))
    angle_dev = float(np.mean([abs(a - 90.0) for a in angles]))
    angle_term = float(np.clip(1.0 - angle_dev / 55.0, 0.0, 1.0))
    solidity = float(np.clip(contour_area / max(quad_area, 1.0), 0.0, 1.0))

    return float(0.46 * edge_term + 0.24 * area_term + 0.16 * angle_term + 0.14 * solidity)


def _extract_quad_candidates(
    binary_map: np.ndarray,
    cue_name: str,
    dilated_grad: np.ndarray,
    grad_thresh: float,
    min_area_ratio: float,
    *,
    score_bias: float = 0.0,
) -> tuple[list[_CandidateQuad], np.ndarray | None]:
    """Extract and score 4-corner polygon candidates from an edge or mask map."""
    h, w = binary_map.shape[:2]
    min_area = min_area_ratio * float(h * w)
    candidates: list[_CandidateQuad] = []
    largest_contour: np.ndarray | None = None
    largest_area = 0.0

    for mode in (cv2.RETR_EXTERNAL, cv2.RETR_LIST):
        contours, _ = cv2.findContours(binary_map.copy(), mode, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area:
                continue
            if area > largest_area:
                largest_area = area
                largest_contour = contour

            hull = cv2.convexHull(contour)
            for poly_src, ref_area in ((contour, area), (hull, float(cv2.contourArea(hull)))):
                perimeter = cv2.arcLength(poly_src, True)
                if perimeter <= 0:
                    continue
                for eps_factor in (0.015, 0.022, 0.032, 0.045):
                    approx = cv2.approxPolyDP(poly_src, eps_factor * perimeter, True)
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        quad = order_points(approx.reshape(4, 2).astype(np.float32))
                        score = _score_quad(
                            quad,
                            contour_area=ref_area,
                            img_shape=(h, w),
                            dilated_grad=dilated_grad,
                            grad_thresh=grad_thresh,
                            min_area_ratio=min_area_ratio,
                        )
                        if score is not None:
                            candidates.append(
                                _CandidateQuad(
                                    corners=quad,
                                    cue=cue_name,
                                    score=min(1.0, score + score_bias),
                                )
                            )
                        break

    return candidates, largest_contour


def detect_document(
    image: np.ndarray,
    *,
    target_height: int = 720,
    blur_ksize: int = 5,
    canny_low: int = 50,
    canny_high: int = 150,
    auto_canny: bool = True,
    min_area_ratio: float = 0.06,
) -> DetectionResult:
    """Detect the document quadrilateral using multi-cue classical CV with geometric scoring.

    When ``auto_canny=True`` (default), combines three deterministic cues:
      1. Auto-Canny edges on morphologically text-suppressed grayscale,
      2. Log-luminance Otsu foreground mask (improves tolerance to cast shadows),
      3. CIELAB neutral-chroma contrast mask (separates white paper from colored/wood desks).
    When ``auto_canny=False``, uses only the explicit user-supplied Canny thresholds so
    manual parameter tuning behaves transparently.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    resized, ratio = _resize_to_height(image, target_height)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized.copy()

    ksize = _ensure_odd(blur_ksize, minimum=3)
    blurred = cv2.GaussianBlur(gray, (ksize, ksize), 0)

    # Morphological closing suppresses internal dark ink strokes while keeping outer paper boundaries.
    morph_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    text_suppressed = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, morph_k, iterations=2)
    text_suppressed = cv2.GaussianBlur(text_suppressed, (ksize, ksize), 0)

    # Gradient magnitude reference used for perimeter edge-support scoring (dilated once).
    gx = cv2.Sobel(text_suppressed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(text_suppressed, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    if resized.ndim == 3:
        # Include color-channel gradients so isoluminant paper-vs-desk boundaries earn support.
        lab_ref = cv2.cvtColor(cv2.GaussianBlur(resized, (ksize, ksize), 0), cv2.COLOR_BGR2LAB)
        _, a_ref, b_ref = cv2.split(lab_ref)
        ga = cv2.magnitude(cv2.Sobel(a_ref, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a_ref, cv2.CV_32F, 0, 1, ksize=3))
        gb = cv2.magnitude(cv2.Sobel(b_ref, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b_ref, cv2.CV_32F, 0, 1, ksize=3))
        grad_mag = np.maximum(grad_mag, 2.0 * np.hypot(ga, gb))
    dilated_grad = cv2.dilate(grad_mag, np.ones((5, 5), np.uint8))
    nonzero_grad = grad_mag[grad_mag > 2.0]
    grad_thresh = float(np.clip(np.percentile(nonzero_grad, 72) if nonzero_grad.size else 20.0, 12.0, 95.0))

    if auto_canny:
        c_low, c_high = compute_auto_canny_thresholds(text_suppressed)
    else:
        c_low, c_high = int(canny_low), int(canny_high)

    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    raw_edges = cv2.Canny(text_suppressed, c_low, c_high, L2gradient=True)
    edges = cv2.morphologyEx(raw_edges, cv2.MORPH_CLOSE, close_k, iterations=1)

    all_candidates: list[_CandidateQuad] = []
    largest_fallback_contour: np.ndarray | None = None

    # Cue 1: Canny edge map (small precision tie-breaker over morphological masks)
    c1, lc1 = _extract_quad_candidates(
        edges, "canny_edge", dilated_grad, grad_thresh, min_area_ratio, score_bias=0.015
    )
    all_candidates.extend(c1)
    largest_fallback_contour = lc1

    if auto_canny:
        raw_edges_direct = cv2.Canny(blurred, c_low, c_high, L2gradient=True)
        edges_direct = cv2.morphologyEx(raw_edges_direct, cv2.MORPH_CLOSE, close_k, iterations=1)
        c1b, lc1b = _extract_quad_candidates(
            edges_direct, "canny_edge", dilated_grad, grad_thresh, min_area_ratio, score_bias=0.015
        )
        all_candidates.extend(c1b)
        if largest_fallback_contour is None:
            largest_fallback_contour = lc1b

        # Cue 2: Homomorphic log-luminance Otsu mask (compresses multiplicative shadow attenuation)
        log_luma = np.log1p(text_suppressed.astype(np.float32))
        log_u8 = cv2.normalize(log_luma, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        _, otsu_mask = cv2.threshold(log_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        otsu_clean = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, mask_k, iterations=1)
        otsu_clean = cv2.morphologyEx(otsu_clean, cv2.MORPH_OPEN, mask_k, iterations=1)
        c2, lc2 = _extract_quad_candidates(
            otsu_clean, "morph_otsu", dilated_grad, grad_thresh, min_area_ratio
        )
        all_candidates.extend(c2)
        if largest_fallback_contour is None:
            largest_fallback_contour = lc2

        # Cue 3: CIELAB low-chroma separation (robust on colored/wood desks & isoluminant paper)
        if resized.ndim == 3:
            lab = cv2.cvtColor(cv2.GaussianBlur(resized, (ksize, ksize), 0), cv2.COLOR_BGR2LAB)
            _, a_ch, b_ch = cv2.split(lab)
            chroma = np.hypot(a_ch.astype(np.float32) - 128.0, b_ch.astype(np.float32) - 128.0)
            if float(np.std(chroma)) > 2.5:
                chroma_u8 = cv2.normalize(chroma, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                _, low_chroma_mask = cv2.threshold(
                    chroma_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
                )
                low_chroma_clean = cv2.morphologyEx(low_chroma_mask, cv2.MORPH_CLOSE, mask_k, iterations=2)
                low_chroma_clean = cv2.morphologyEx(low_chroma_clean, cv2.MORPH_OPEN, mask_k, iterations=1)
                c3, lc3 = _extract_quad_candidates(
                    low_chroma_clean, "lab_chroma", dilated_grad, grad_thresh, min_area_ratio
                )
                all_candidates.extend(c3)
                if largest_fallback_contour is None:
                    largest_fallback_contour = lc3

    used_fallback = False
    fallback_reason: str | None = None

    if all_candidates:
        best = max(all_candidates, key=lambda c: c.score)
        detected_quad = best.corners
        detector_cue = best.cue
        confidence = float(np.clip(best.score, 0.0, 1.0))
    else:
        used_fallback = True
        confidence = 0.0
        h, w = resized.shape[:2]
        img_area = float(h * w)
        use_min_rect = False
        if largest_fallback_contour is not None:
            rect = cv2.minAreaRect(largest_fallback_contour)
            box = cv2.boxPoints(rect).astype(np.float32)
            box_area = float(cv2.contourArea(box))
            contour_area = float(cv2.contourArea(largest_fallback_contour))
            # Only accept min_area_rect if it encloses a plausible page-sized solid region.
            if (
                0.20 * img_area <= box_area <= 0.95 * img_area
                and (contour_area / max(box_area, 1.0)) >= 0.55
            ):
                detected_quad = box
                fallback_reason = "min_area_rect"
                detector_cue = "fallback:min_area_rect"
                use_min_rect = True

        if not use_min_rect:
            detected_quad = np.array(
                [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                dtype=np.float32,
            )
            fallback_reason = "full_image"
            detector_cue = "fallback:full_image"

    ordered_resized = order_points(detected_quad)
    overlay = _draw_contour_overlay(resized, ordered_resized, used_fallback)

    orig_h, orig_w = image.shape[:2]
    corners_orig = ordered_resized * ratio
    corners_orig[:, 0] = np.clip(corners_orig[:, 0], 0, orig_w - 1)
    corners_orig[:, 1] = np.clip(corners_orig[:, 1], 0, orig_h - 1)

    return DetectionResult(
        corners=corners_orig.astype(np.float32),
        resized=resized,
        gray=gray,
        text_suppressed=text_suppressed,
        edges=edges,
        contour_overlay=overlay,
        used_fallback=used_fallback,
        fallback_reason=fallback_reason,
        detector_cue=detector_cue,
        confidence=confidence,
        candidate_count=len(all_candidates),
        canny_thresholds=(c_low, c_high),
    )


def detect_document_contour(
    image: np.ndarray,
    *,
    target_height: int = 720,
    blur_ksize: int = 5,
    canny_low: int = 50,
    canny_high: int = 150,
    auto_canny: bool = True,
    min_area_ratio: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, str | None]:
    """Backward-compatible tuple wrapper around :func:`detect_document`."""
    det = detect_document(
        image,
        target_height=target_height,
        blur_ksize=blur_ksize,
        canny_low=canny_low,
        canny_high=canny_high,
        auto_canny=auto_canny,
        min_area_ratio=min_area_ratio,
    )
    return (
        det.corners,
        det.resized,
        det.gray,
        det.edges,
        det.contour_overlay,
        det.used_fallback,
        det.fallback_reason,
    )


def _sauvola_binarize(gray: np.ndarray, *, window_size: int = 25, k: float = 0.2, r: float = 128.0) -> np.ndarray:
    """Sauvola & Pietikainen (2000) local adaptive document binarization via box filters.

    Computes T(x, y) = mean * (1 + k * (std / R - 1)), suppressing background noise
    in uniform margins where local std is small while preserving ink under shadows.
    """
    w = _ensure_odd(window_size, minimum=5)
    gray_f = gray.astype(np.float32)
    mean = cv2.boxFilter(gray_f, ddepth=-1, ksize=(w, w), borderType=cv2.BORDER_REPLICATE)
    sq_mean = cv2.boxFilter(gray_f * gray_f, ddepth=-1, ksize=(w, w), borderType=cv2.BORDER_REPLICATE)
    variance = np.maximum(sq_mean - mean * mean, 0.0)
    std = np.sqrt(variance)
    threshold = mean * (1.0 + float(k) * (std / float(r) - 1.0))
    return np.where(gray_f > threshold, 255, 0).astype(np.uint8)


def enhance_scan(
    image: np.ndarray,
    mode: EnhanceMode = "sauvola",
    *,
    block_size: int = 25,
    c_offset: int = 10,
    sauvola_k: float = 0.20,
) -> np.ndarray:
    """Post-process a warped document image into a legible scan.

    Args:
        image: Warped BGR or grayscale document image.
        mode: One of 'sauvola', 'bw', 'gray', 'color', or 'original'.
        block_size: Window size for Sauvola or adaptive Gaussian binarization.
        c_offset: Offset constant C for Gaussian adaptive thresholding ('bw').
        sauvola_k: Sensitivity factor k for Sauvola binarization ('sauvola').
    """
    if mode == "original":
        return image.copy()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    if mode == "gray":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    if mode == "sauvola":
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        return _sauvola_binarize(smooth, window_size=block_size, k=sauvola_k)

    if mode == "bw":
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        bsize = _ensure_odd(block_size, minimum=3)
        return cv2.adaptiveThreshold(
            smooth,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            bsize,
            int(c_offset),
        )

    if mode == "color":
        if image.ndim != 3:
            return enhance_scan(image, mode="gray")
        # Resolution-scaled morphological closing estimates paper background without border dilation halos.
        min_dim = min(image.shape[:2])
        close_k = _ensure_odd(max(15, min(35, min_dim // 18)), minimum=11)
        bg_blur_k = _ensure_odd(max(21, min(55, min_dim // 12)), minimum=15)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))

        normalized: list[np.ndarray] = []
        for plane in cv2.split(image):
            closed = cv2.morphologyEx(plane, cv2.MORPH_CLOSE, kernel)
            background = cv2.GaussianBlur(closed, (bg_blur_k, bg_blur_k), 0).astype(np.float32)
            # Division normalization flattens multiplicative shadows while keeping ink hues intact.
            ratio = (plane.astype(np.float32) / np.maximum(background, 1.0)) * 252.0
            normalized.append(np.clip(ratio, 0, 255).astype(np.uint8))
        return cv2.merge(normalized)

    raise ValueError(f"Unsupported enhancement mode: {mode!r}")


def _build_geometry_diagnostics(
    corners: np.ndarray,
    image_shape: tuple[int, int],
    homography: np.ndarray,
    output_size: tuple[int, int],
) -> GeometryDiagnostics:
    ordered = order_points(corners)
    tl, tr, br, bl = ordered
    top = float(np.linalg.norm(tr - tl))
    right = float(np.linalg.norm(br - tr))
    bottom = float(np.linalg.norm(br - bl))
    left = float(np.linalg.norm(bl - tl))

    img_area = float(image_shape[0] * image_shape[1])
    area_ratio = float(cv2.contourArea(ordered)) / max(img_area, 1.0)
    cond = float(np.linalg.cond(homography))
    angles = compute_interior_angles(ordered)

    return GeometryDiagnostics(
        homography=homography,
        condition_number=cond,
        area_ratio=area_ratio,
        interior_angles_deg=angles,
        side_lengths_px=(top, right, bottom, left),
        foreshortening_x=min(top, bottom) / max(top, bottom, 1e-6),
        foreshortening_y=min(left, right) / max(left, right, 1e-6),
        output_size=output_size,
    )


def scan_document(
    image: np.ndarray,
    *,
    mode: EnhanceMode = "sauvola",
    blur_ksize: int = 5,
    canny_low: int = 50,
    canny_high: int = 150,
    auto_canny: bool = True,
    block_size: int = 25,
    c_offset: int = 10,
    sauvola_k: float = 0.20,
    page_aspect: PageAspect = "auto",
    manual_corners: np.ndarray | None = None,
) -> ScanResult:
    """Run the full classical CV document scanning pipeline with stage telemetry."""
    t0 = time.perf_counter()
    det = detect_document(
        image,
        blur_ksize=blur_ksize,
        canny_low=canny_low,
        canny_high=canny_high,
        auto_canny=auto_canny,
    )
    t_detect = time.perf_counter()

    corners_orig = det.corners
    overlay = det.contour_overlay
    used_fallback = det.used_fallback
    fallback_reason = det.fallback_reason
    detector_cue = det.detector_cue
    confidence = det.confidence

    if manual_corners is not None:
        corners_orig = order_points(manual_corners)
        orig_h, orig_w = image.shape[:2]
        corners_orig[:, 0] = np.clip(corners_orig[:, 0], 0, orig_w - 1)
        corners_orig[:, 1] = np.clip(corners_orig[:, 1], 0, orig_h - 1)
        ratio = image.shape[0] / float(det.resized.shape[0])
        overlay = _draw_contour_overlay(det.resized, corners_orig / ratio, used_fallback=False)
        used_fallback = False
        fallback_reason = None
        detector_cue = "manual"
        confidence = 1.0

    warped, homography = four_point_transform_with_homography(
        image,
        corners_orig,
        page_aspect=page_aspect,
    )
    t_warp = time.perf_counter()

    enhanced = enhance_scan(
        warped,
        mode=mode,
        block_size=block_size,
        c_offset=c_offset,
        sauvola_k=sauvola_k,
    )
    t_enhance = time.perf_counter()

    geometry = _build_geometry_diagnostics(
        corners_orig,
        image.shape[:2],
        homography,
        (int(warped.shape[1]), int(warped.shape[0])),
    )
    sharpness = compute_sharpness(warped)
    timings = {
        "detect_ms": round((t_detect - t0) * 1000.0, 2),
        "warp_ms": round((t_warp - t_detect) * 1000.0, 2),
        "enhance_ms": round((t_enhance - t_warp) * 1000.0, 2),
        "total_ms": round((t_enhance - t0) * 1000.0, 2),
    }

    return ScanResult(
        original=image.copy(),
        resized=det.resized,
        gray=det.gray,
        text_suppressed=det.text_suppressed,
        edges=det.edges,
        contour_overlay=overlay,
        warped=warped,
        enhanced=enhanced,
        corners=corners_orig,
        used_fallback=used_fallback,
        fallback_reason=fallback_reason,
        detector_cue=detector_cue,
        confidence=confidence,
        candidate_count=det.candidate_count,
        canny_thresholds=det.canny_thresholds,
        geometry=geometry,
        sharpness_var=sharpness,
        timings_ms=timings,
    )


def export_pdf_bytes(pages: Sequence[np.ndarray], *, resolution_dpi: float = 150.0) -> bytes:
    """Encode one or more OpenCV BGR/grayscale scans as a multi-page PDF byte stream."""
    if not pages:
        raise ValueError("At least one page image is required to export a PDF.")

    pil_pages: list[Image.Image] = []
    for page in pages:
        if page.ndim == 2:
            pil_pages.append(Image.fromarray(page, mode="L").convert("RGB"))
        else:
            rgb = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)
            pil_pages.append(Image.fromarray(rgb, mode="RGB"))

    buf = io.BytesIO()
    pil_pages[0].save(
        buf,
        format="PDF",
        resolution=float(resolution_dpi),
        save_all=len(pil_pages) > 1,
        append_images=pil_pages[1:],
    )
    return buf.getvalue()


def save_pdf(pages: Sequence[np.ndarray], output_path: Path | str, *, resolution_dpi: float = 150.0) -> Path:
    """Write one or more scanned images to a multi-page PDF on disk."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(export_pdf_bytes(pages, resolution_dpi=resolution_dpi))
    return dest
