"""Classical computer vision document and receipt scanner package."""

from .camera import (
    CornerStabilityTracker,
    StabilityStatus,
    draw_stability_hud,
    open_capture,
    parse_camera_source,
)
from .pipeline import (
    EnhanceMode,
    ScanResult,
    detect_document_contour,
    enhance_scan,
    four_point_transform,
    order_points,
    scan_document,
)

__all__ = [
    "CornerStabilityTracker",
    "EnhanceMode",
    "ScanResult",
    "StabilityStatus",
    "detect_document_contour",
    "draw_stability_hud",
    "enhance_scan",
    "four_point_transform",
    "open_capture",
    "order_points",
    "parse_camera_source",
    "scan_document",
]
