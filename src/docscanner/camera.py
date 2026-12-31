"""Live camera stream utilities, focus-gated corner stability tracking, and HUD rendering."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pipeline import order_points


@dataclass
class StabilityStatus:
    """Snapshot of temporal corner stability and focus readiness across recent frames."""

    is_valid_quad: bool
    mean_corner_shift: float | None
    stable_frames: int
    required_frames: int
    progress: float  # 0.0 to 1.0
    is_locked: bool
    smoothed_corners: np.ndarray | None
    sharpness_var: float | None = None
    is_sharp_enough: bool = True


def parse_camera_source(source: str | int) -> int | str:
    """Convert a user-provided camera identifier into an OpenCV VideoCapture source.

    Numeric strings like ``"0"`` or ``"1"`` become integer device indices (for USB or
    virtual webcams such as DroidCam/Iriun). Stream URLs (``http://...``, ``rtsp://...``)
    are returned as stripped strings.
    """
    if isinstance(source, int):
        if source < 0:
            raise ValueError(f"Camera index must be >= 0, got {source}")
        return source

    cleaned = str(source).strip()
    if not cleaned:
        raise ValueError("Camera source cannot be empty.")

    if cleaned.isdigit():
        return int(cleaned)

    return cleaned


class CornerStabilityTracker:
    """Track 4-corner stability across consecutive frames for steady auto-capture.

    Smooths frame-to-frame corner jitter with an exponential moving average (EMA)
    and optionally gates capture lock on Laplacian focus variance to prevent
    saving motion-blurred frames.
    """

    def __init__(
        self,
        *,
        required_frames: int = 8,
        max_shift_px: float = 18.0,
        ema_alpha: float = 0.45,
        min_sharpness: float = 0.0,
    ) -> None:
        if required_frames < 1:
            raise ValueError("required_frames must be >= 1")
        if max_shift_px <= 0:
            raise ValueError("max_shift_px must be > 0")
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if min_sharpness < 0:
            raise ValueError("min_sharpness must be >= 0")

        self.required_frames = int(required_frames)
        self.max_shift_px = float(max_shift_px)
        self.ema_alpha = float(ema_alpha)
        self.min_sharpness = float(min_sharpness)
        self.reset()

    def reset(self) -> None:
        """Clear accumulated frame history."""
        self._prev_corners: np.ndarray | None = None
        self._smoothed_corners: np.ndarray | None = None
        self._stable_frames = 0

    def update(
        self,
        corners: np.ndarray | None,
        *,
        used_fallback: bool,
        sharpness_var: float | None = None,
    ) -> StabilityStatus:
        """Update tracker state with the current frame's detected corners and optional focus score."""
        if used_fallback or corners is None:
            self.reset()
            return StabilityStatus(
                is_valid_quad=False,
                mean_corner_shift=None,
                stable_frames=0,
                required_frames=self.required_frames,
                progress=0.0,
                is_locked=False,
                smoothed_corners=None,
                sharpness_var=sharpness_var,
                is_sharp_enough=False,
            )

        ordered = order_points(corners)
        is_sharp = True if sharpness_var is None else (sharpness_var >= self.min_sharpness)

        if self._prev_corners is None:
            self._prev_corners = ordered
            self._smoothed_corners = ordered.copy()
            self._stable_frames = 1
            shift: float | None = 0.0
        else:
            per_corner_dist = np.linalg.norm(ordered - self._prev_corners, axis=1)
            shift = float(np.mean(per_corner_dist))
            self._prev_corners = ordered

            if shift <= self.max_shift_px:
                self._stable_frames += 1
                assert self._smoothed_corners is not None
                self._smoothed_corners = (
                    self.ema_alpha * ordered + (1.0 - self.ema_alpha) * self._smoothed_corners
                ).astype(np.float32)
            else:
                self._stable_frames = 1
                self._smoothed_corners = ordered.copy()

        progress = min(1.0, self._stable_frames / float(self.required_frames))
        is_locked = (self._stable_frames >= self.required_frames) and is_sharp

        return StabilityStatus(
            is_valid_quad=True,
            mean_corner_shift=shift,
            stable_frames=self._stable_frames,
            required_frames=self.required_frames,
            progress=progress,
            is_locked=is_locked,
            smoothed_corners=None if self._smoothed_corners is None else self._smoothed_corners.copy(),
            sharpness_var=sharpness_var,
            is_sharp_enough=is_sharp,
        )


def open_capture(source: str | int, *, buffer_size: int = 1) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture configured for low-latency live streaming."""
    parsed = parse_camera_source(source)
    cap = cv2.VideoCapture(parsed)
    if not cap.isOpened():
        cap.release()
        raise ConnectionError(f"Could not open camera stream: {parsed!r}")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, float(max(1, buffer_size)))
    return cap


def draw_stability_hud(
    frame: np.ndarray,
    status: StabilityStatus,
    *,
    mode_label: str | None = None,
    latency_ms: float | None = None,
) -> np.ndarray:
    """Overlay a technical telemetry HUD onto a live preview frame."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    panel_w = min(330, max(190, int(w * 0.44)))
    panel_h = 66 if (mode_label or status.sharpness_var is not None) else 52
    x0, y0 = 14, 14

    # Translucent dark slate backing panel
    region = canvas[y0 : min(h, y0 + panel_h), x0 : min(w, x0 + panel_w)]
    if region.size > 0:
        backdrop = np.full_like(region, (22, 22, 20))
        cv2.addWeighted(backdrop, 0.80, region, 0.20, 0, region)
        cv2.rectangle(
            canvas,
            (x0, y0),
            (min(w - 1, x0 + panel_w), min(h - 1, y0 + panel_h)),
            (95, 92, 86),
            1,
        )

    bar_x = x0 + 10
    bar_y = y0 + 10
    bar_w = max(40, panel_w - 20)
    bar_h = 8

    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (62, 60, 56), -1)

    if status.is_locked:
        bar_color = (76, 175, 110)
        headline = "LOCKED  |  STEADY QUAD"
    elif status.is_valid_quad and not status.is_sharp_enough:
        bar_color = (52, 130, 217)
        headline = "HOLD FOCUS  |  LOW SHARPNESS"
    elif status.is_valid_quad:
        bar_color = (43, 130, 217)
        headline = f"TRACKING  |  {status.stable_frames}/{status.required_frames} FRAMES"
    else:
        bar_color = (62, 74, 196)
        headline = "SEARCHING  |  NO 4-CORNER QUAD"

    fill_w = int(round(bar_w * status.progress))
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)

    cv2.putText(
        canvas,
        headline,
        (bar_x, bar_y + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (238, 235, 228),
        1,
        cv2.LINE_AA,
    )

    meta_parts: list[str] = []
    if status.mean_corner_shift is not None:
        meta_parts.append(f"d={status.mean_corner_shift:.1f}px")
    if status.sharpness_var is not None:
        meta_parts.append(f"focus={status.sharpness_var:.0f}")
    if latency_ms is not None:
        meta_parts.append(f"{latency_ms:.0f}ms")
    if mode_label:
        meta_parts.append(mode_label.upper())

    if meta_parts and panel_h >= 60:
        cv2.putText(
            canvas,
            "  |  ".join(meta_parts),
            (bar_x, bar_y + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (172, 168, 160),
            1,
            cv2.LINE_AA,
        )

    return canvas
