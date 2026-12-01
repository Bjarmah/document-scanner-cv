"""Live camera stream utilities and temporal corner stability tracking."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pipeline import order_points


@dataclass
class StabilityStatus:
    """Snapshot of temporal corner stability across recent frames."""

    is_valid_quad: bool
    mean_corner_shift: float | None
    stable_frames: int
    required_frames: int
    progress: float  # 0.0 to 1.0
    is_locked: bool
    smoothed_corners: np.ndarray | None


def parse_camera_source(source: str | int) -> int | str:
    """Convert a user-provided camera identifier into an OpenCV VideoCapture source.

    Numeric strings like ``"0"`` or ``"1"`` become integer device indices (for local or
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
    """Track 4-corner stability across consecutive frames to enable steady auto-capture.

    Why this exists:
        Single-frame contour detection jitters when holding a phone by hand. By checking
        how far each corner moves between frames and smoothing with an exponential moving
        average (EMA), we avoid blurry mid-motion captures and stabilize the overlay.
    """

    def __init__(
        self,
        *,
        required_frames: int = 8,
        max_shift_px: float = 18.0,
        ema_alpha: float = 0.45,
    ) -> None:
        if required_frames < 1:
            raise ValueError("required_frames must be >= 1")
        if max_shift_px <= 0:
            raise ValueError("max_shift_px must be > 0")
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")

        self.required_frames = int(required_frames)
        self.max_shift_px = float(max_shift_px)
        self.ema_alpha = float(ema_alpha)
        self.reset()

    def reset(self) -> None:
        """Clear accumulated frame history."""
        self._prev_corners: np.ndarray | None = None
        self._smoothed_corners: np.ndarray | None = None
        self._stable_frames = 0

    def update(self, corners: np.ndarray | None, *, used_fallback: bool) -> StabilityStatus:
        """Update tracker state with the current frame's detected corners."""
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
            )

        ordered = order_points(corners)

        if self._prev_corners is None:
            self._prev_corners = ordered
            self._smoothed_corners = ordered.copy()
            self._stable_frames = 1
            shift: float | None = 0.0
        else:
            # Measure average Euclidean shift across the 4 matching corners.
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
                # Significant camera motion: restart stability counter at the new pose.
                self._stable_frames = 1
                self._smoothed_corners = ordered.copy()

        progress = min(1.0, self._stable_frames / float(self.required_frames))
        is_locked = self._stable_frames >= self.required_frames

        return StabilityStatus(
            is_valid_quad=True,
            mean_corner_shift=shift,
            stable_frames=self._stable_frames,
            required_frames=self.required_frames,
            progress=progress,
            is_locked=is_locked,
            smoothed_corners=None if self._smoothed_corners is None else self._smoothed_corners.copy(),
        )


def open_capture(source: str | int, *, buffer_size: int = 1) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture configured for low-latency live streaming."""
    parsed = parse_camera_source(source)
    cap = cv2.VideoCapture(parsed)
    if not cap.isOpened():
        cap.release()
        raise ConnectionError(f"Could not open camera stream: {parsed!r}")

    # Minimize internal frame buffering so Wi-Fi IP streams stay near real time.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, float(max(1, buffer_size)))
    return cap


def draw_stability_hud(frame: np.ndarray, status: StabilityStatus) -> np.ndarray:
    """Overlay a lightweight stability bar and lock indicator onto a preview frame."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    bar_w = min(280, max(120, w // 3))
    bar_h = 18
    x0, y0 = 16, 16

    cv2.rectangle(canvas, (x0 - 4, y0 - 4), (x0 + bar_w + 4, y0 + bar_h + 28), (20, 20, 20), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, y0 + bar_h), (80, 80, 80), 1)

    fill_w = int(round(bar_w * status.progress))
    if status.is_locked:
        bar_color = (40, 210, 80)
        label = "LOCKED - STEADY"
    elif status.is_valid_quad:
        bar_color = (0, 195, 255)
        label = f"Hold steady... {int(round(status.progress * 100))}%"
    else:
        bar_color = (60, 80, 220)
        label = "Searching for 4 corners..."

    if fill_w > 0:
        cv2.rectangle(canvas, (x0, y0), (x0 + fill_w, y0 + bar_h), bar_color, -1)

    cv2.putText(
        canvas,
        label,
        (x0, y0 + bar_h + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas
