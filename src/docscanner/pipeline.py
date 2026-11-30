"""Core classical computer vision pipeline for perspective document scanning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

EnhanceMode = Literal["bw", "gray", "color", "original"]


@dataclass
class ScanResult:
    """Container for the final scan and every intermediate CV stage."""

    original: np.ndarray
    resized: np.ndarray
    gray: np.ndarray
    edges: np.ndarray
    contour_overlay: np.ndarray
    warped: np.ndarray
    enhanced: np.ndarray
    corners: np.ndarray  # shape (4, 2) in original image coordinates, ordered TL, TR, BR, BL
    used_fallback: bool
    fallback_reason: str | None


def _ensure_odd(value: int, minimum: int = 3) -> int:
    """Return an odd integer >= minimum (required by OpenCV kernel sizes)."""
    val = max(minimum, int(value))
    return val if val % 2 == 1 else val + 1


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order four 2D points as [top-left, top-right, bottom-right, bottom-left].

    Args:
        pts: Array of shape (4, 2) representing quadrilateral vertices.

    Returns:
        np.ndarray of shape (4, 2) with float32 coordinates in TL, TR, BR, BL order.
    """
    pts_arr = np.asarray(pts, dtype=np.float32)
    if pts_arr.shape != (4, 2):
        raise ValueError(f"Expected points of shape (4, 2), got {pts_arr.shape}")

    rect = np.zeros((4, 2), dtype=np.float32)

    # Top-left has the smallest (x + y); bottom-right has the largest (x + y).
    sums = pts_arr.sum(axis=1)
    rect[0] = pts_arr[np.argmin(sums)]
    rect[2] = pts_arr[np.argmax(sums)]

    # Top-right has the smallest (y - x); bottom-left has the largest (y - x).
    diffs = np.diff(pts_arr, axis=1).ravel()
    rect[1] = pts_arr[np.argmin(diffs)]
    rect[3] = pts_arr[np.argmax(diffs)]

    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Warp a quadrilateral region of an image into a top-down rectangular view.

    Args:
        image: Input BGR or grayscale image.
        pts: Four corner points of shape (4, 2) in original image coordinates.

    Returns:
        Perspective-corrected top-down image.
    """
    rect = order_points(pts)
    tl, tr, br, bl = rect

    width_bottom = float(np.linalg.norm(br - bl))
    width_top = float(np.linalg.norm(tr - tl))
    max_width = max(1, int(round(max(width_bottom, width_top))))

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = max(1, int(round(max(height_right, height_left))))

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
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def _resize_to_height(image: np.ndarray, target_height: int) -> tuple[np.ndarray, float]:
    """Resize image so height <= target_height while keeping aspect ratio."""
    orig_h, orig_w = image.shape[:2]
    if orig_h <= target_height:
        return image.copy(), 1.0

    ratio = orig_h / float(target_height)
    new_w = max(1, int(round(orig_w / ratio)))
    resized = cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_AREA)
    return resized, ratio


def _draw_contour_overlay(resized: np.ndarray, corners_resized: np.ndarray, used_fallback: bool) -> np.ndarray:
    """Render detected document boundary and labeled corners onto a copy of resized."""
    overlay = resized.copy()
    ordered = order_points(corners_resized)
    poly = ordered.astype(np.int32).reshape((-1, 1, 2))
    color = (0, 200, 80) if not used_fallback else (0, 165, 255)
    cv2.drawContours(overlay, [poly], -1, color, 3)

    labels = ("TL", "TR", "BR", "BL")
    for label, (x, y) in zip(labels, ordered):
        center = (int(round(x)), int(round(y)))
        cv2.circle(overlay, center, 7, (0, 0, 255), -1)
        cv2.putText(
            overlay,
            label,
            (center[0] + 8, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            label,
            (center[0] + 8, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )

    return overlay


def detect_document_contour(
    image: np.ndarray,
    *,
    target_height: int = 720,
    blur_ksize: int = 5,
    canny_low: int = 50,
    canny_high: int = 150,
    min_area_ratio: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, str | None]:
    """Detect the four corners of the largest document-like polygon in the image.

    Returns:
        Tuple of (corners_orig, resized, gray, edges, contour_overlay, used_fallback, fallback_reason).
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    resized, ratio = _resize_to_height(image, target_height)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized.copy()

    ksize = _ensure_odd(blur_ksize, minimum=3)
    blurred = cv2.GaussianBlur(gray, (ksize, ksize), 0)

    raw_edges = cv2.Canny(blurred, int(canny_low), int(canny_high))
    # Close tiny gaps along paper borders caused by shadows or low contrast.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.morphologyEx(raw_edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    resized_area = float(resized.shape[0] * resized.shape[1])
    min_area = min_area_ratio * resized_area

    detected_quad: np.ndarray | None = None
    largest_valid: np.ndarray | None = None

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        if largest_valid is None:
            largest_valid = contour

        perimeter = cv2.arcLength(contour, True)
        for eps_factor in (0.015, 0.02, 0.03, 0.04):
            approx = cv2.approxPolyDP(contour, eps_factor * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                detected_quad = approx.reshape(4, 2).astype(np.float32)
                break
        if detected_quad is not None:
            break

    used_fallback = False
    fallback_reason: str | None = None

    if detected_quad is None:
        used_fallback = True
        if largest_valid is not None:
            rect = cv2.minAreaRect(largest_valid)
            detected_quad = cv2.boxPoints(rect).astype(np.float32)
            fallback_reason = "min_area_rect"
        else:
            h, w = resized.shape[:2]
            detected_quad = np.array(
                [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                dtype=np.float32,
            )
            fallback_reason = "full_image"

    ordered_resized = order_points(detected_quad)
    overlay = _draw_contour_overlay(resized, ordered_resized, used_fallback)

    # Map detected corners back to full-resolution input coordinates.
    orig_h, orig_w = image.shape[:2]
    corners_orig = ordered_resized * ratio
    corners_orig[:, 0] = np.clip(corners_orig[:, 0], 0, orig_w - 1)
    corners_orig[:, 1] = np.clip(corners_orig[:, 1], 0, orig_h - 1)

    return corners_orig, resized, gray, edges, overlay, used_fallback, fallback_reason


def enhance_scan(
    image: np.ndarray,
    mode: EnhanceMode = "bw",
    *,
    block_size: int = 21,
    c_offset: int = 10,
) -> np.ndarray:
    """Post-process a warped document image to look like a clean scan.

    Args:
        image: Warped BGR or grayscale document image.
        mode: One of 'bw', 'gray', 'color', or 'original'.
        block_size: Neighborhood size for adaptive thresholding in 'bw' mode.
        c_offset: Constant subtracted from mean in adaptive thresholding.
    """
    if mode == "original":
        return image.copy()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    if mode == "gray":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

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
        # Estimate uneven illumination per channel and normalize white paper background.
        planes = cv2.split(image)
        normalized = []
        kernel = np.ones((7, 7), np.uint8)
        for plane in planes:
            dilated = cv2.dilate(plane, kernel)
            background = cv2.medianBlur(dilated, 21)
            diff = 255 - cv2.absdiff(plane, background)
            norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            normalized.append(norm)
        return cv2.merge(normalized)

    raise ValueError(f"Unsupported enhancement mode: {mode!r}")


def scan_document(
    image: np.ndarray,
    *,
    mode: EnhanceMode = "bw",
    blur_ksize: int = 5,
    canny_low: int = 50,
    canny_high: int = 150,
    block_size: int = 21,
    c_offset: int = 10,
    manual_corners: np.ndarray | None = None,
) -> ScanResult:
    """Run the full classical CV document scanning pipeline."""
    corners_orig, resized, gray, edges, overlay, used_fallback, fallback_reason = detect_document_contour(
        image,
        blur_ksize=blur_ksize,
        canny_low=canny_low,
        canny_high=canny_high,
    )

    if manual_corners is not None:
        corners_orig = order_points(manual_corners)
        ratio = image.shape[0] / float(resized.shape[0])
        overlay = _draw_contour_overlay(resized, corners_orig / ratio, used_fallback=False)
        used_fallback = False
        fallback_reason = None

    warped = four_point_transform(image, corners_orig)
    enhanced = enhance_scan(warped, mode=mode, block_size=block_size, c_offset=c_offset)

    return ScanResult(
        original=image.copy(),
        resized=resized,
        gray=gray,
        edges=edges,
        contour_overlay=overlay,
        warped=warped,
        enhanced=enhanced,
        corners=corners_orig,
        used_fallback=used_fallback,
        fallback_reason=fallback_reason,
    )
