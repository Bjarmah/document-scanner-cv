"""Native high-FPS OpenCV live scanner for phone IP streams or webcams."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docscanner import (  # noqa: E402
    CornerStabilityTracker,
    compute_sharpness,
    detect_document,
    draw_stability_hud,
    enhance_scan,
    four_point_transform,
    open_capture,
    save_pdf,
)

_MODES = ("sauvola", "color", "gray", "bw", "original")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time OpenCV Document Scanner for phone IP streams or webcams.",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. 0) or IP stream URL (e.g. http://192.168.0.100:8080/video).",
    )
    parser.add_argument(
        "--mode",
        choices=_MODES,
        default="sauvola",
        help="Enhancement mode for the live warped preview (default: sauvola).",
    )
    parser.add_argument("--output-dir", default="output", help="Directory for saved scans.")
    parser.add_argument("--steady-frames", type=int, default=10, help="Frames needed for auto-capture lock.")
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=40.0,
        help="Minimum Laplacian focus variance required before auto-capture triggers.",
    )
    parser.add_argument("--auto-capture", action="store_true", help="Automatically save once corners lock steady.")
    return parser


def _resize_to_match_height(img: np.ndarray, target_h: int) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ratio = target_h / float(img.shape[0])
    new_w = max(1, int(round(img.shape[1] * ratio)))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


def main() -> int:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_capture(args.source)
    tracker = CornerStabilityTracker(
        required_frames=args.steady_frames,
        min_sharpness=args.min_sharpness,
    )
    auto_capture = bool(args.auto_capture)
    mode_idx = _MODES.index(args.mode)
    saved_pages: list[np.ndarray] = []

    print(
        "Live scanner started. Controls: "
        "[Space] Save PNG | [P] Export session PDF | [M] Cycle mode | [A] Toggle auto-capture | [Q/Esc] Quit"
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Stream ended or failed to read frame.", file=sys.stderr)
                break

            t0 = time.perf_counter()
            mode = _MODES[mode_idx]
            det = detect_document(frame, target_height=480)
            sharp = compute_sharpness(det.gray)
            status = tracker.update(det.corners, used_fallback=det.used_fallback, sharpness_var=sharp)

            active_corners = status.smoothed_corners if status.smoothed_corners is not None else det.corners
            warped = four_point_transform(frame, active_corners)
            scanned = enhance_scan(warped, mode=mode)  # type: ignore[arg-type]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            hud = draw_stability_hud(det.contour_overlay, status, mode_label=mode, latency_ms=elapsed_ms)
            right_pane = _resize_to_match_height(scanned, hud.shape[0])
            combined = np.hstack([hud, right_pane])
            cv2.imshow("Document Scanner (Camera | Rectified Scan)", combined)

            if auto_capture and status.is_locked:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = out_dir / f"live_scan_{stamp}_{len(saved_pages)}.png"
                cv2.imwrite(str(save_path), scanned)
                saved_pages.append(scanned.copy())
                print(f"[Auto-captured] Saved {save_path} (focus={sharp:.0f})")
                tracker.reset()

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = out_dir / f"live_scan_{stamp}_{len(saved_pages)}.png"
                cv2.imwrite(str(save_path), scanned)
                saved_pages.append(scanned.copy())
                print(f"[Manual] Saved {save_path}")
            elif key == ord("m"):
                mode_idx = (mode_idx + 1) % len(_MODES)
                print(f"Enhancement mode -> {_MODES[mode_idx]}")
            elif key == ord("p"):
                if saved_pages:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    pdf_path = save_pdf(saved_pages, out_dir / f"live_session_{stamp}.pdf")
                    print(f"[PDF] Exported {len(saved_pages)} pages to {pdf_path}")
                else:
                    print("No captured pages yet. Press [Space] first.")
            elif key == ord("a"):
                auto_capture = not auto_capture
                print(f"Auto-capture {'ENABLED' if auto_capture else 'DISABLED'}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
