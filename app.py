"""Streamlit web UI for the Classical CV Document & Receipt Scanner."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docscanner import (  # noqa: E402
    CornerStabilityTracker,
    detect_document_contour,
    draw_stability_hud,
    open_capture,
    scan_document,
)
from docscanner.samples import make_synthetic_notes, make_synthetic_receipt  # noqa: E402


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale image to RGB for Streamlit display."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _encode_png(img: np.ndarray) -> bytes:
    """Encode an OpenCV image array into PNG bytes for download."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode output PNG.")
    return buf.tobytes()


def _render_live_stream_mode(
    *,
    blur_ksize: int,
    canny_low: int,
    canny_high: int,
) -> np.ndarray | None:
    """Manage live phone/webcam stream capture and return a captured BGR frame if ready."""
    st.session_state.setdefault("live_streaming", False)
    st.session_state.setdefault("captured_frame", None)
    st.session_state.setdefault("last_live_frame", None)

    with st.sidebar:
        st.subheader("Live Stream Settings")
        camera_source = st.text_input(
            "Stream URL or Webcam Index",
            value="0",
            help=(
                "Use '0' or '1' for a USB/virtual webcam (DroidCam, Iriun, Camo), "
                "or an IP stream URL like http://192.168.0.100:8080/video (IP Webcam app)."
            ),
        )
        auto_capture = st.checkbox("Auto-capture when document is steady", value=True)
        required_frames = st.slider("Steady frames to lock", min_value=3, max_value=20, value=8)

    captured = st.session_state["captured_frame"]
    if captured is not None:
        if st.button("🔄 Discard & Resume Live Stream"):
            st.session_state["captured_frame"] = None
            st.session_state["live_streaming"] = True
            st.rerun()
        return captured

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        if st.button("▶️ Start Live Stream", use_container_width=True):
            st.session_state["live_streaming"] = True
    with ctrl2:
        if st.button("📸 Capture Frame Now", use_container_width=True):
            st.session_state["live_streaming"] = False
            if st.session_state["last_live_frame"] is not None:
                st.session_state["captured_frame"] = st.session_state["last_live_frame"]
                st.rerun()
    with ctrl3:
        if st.button("⏹️ Stop Stream", use_container_width=True):
            st.session_state["live_streaming"] = False

    if not st.session_state["live_streaming"]:
        st.info(
            "Enter your phone stream URL (e.g. `http://<phone-ip>:8080/video`) or webcam index (`0`), "
            "then click **Start Live Stream**. When steady corners lock, it auto-captures into the scanner."
        )
        return None

    preview_slot = st.empty()
    progress_slot = st.empty()
    tracker = CornerStabilityTracker(required_frames=required_frames)

    try:
        cap = open_capture(camera_source)
    except (ConnectionError, ValueError) as exc:
        st.session_state["live_streaming"] = False
        st.error(
            f"Could not connect to camera source `{camera_source}`: {exc}\n\n"
            "Check that your phone and PC are on the same Wi-Fi, the stream app is started, "
            "or try webcam index `0` / `1`."
        )
        return None

    try:
        while st.session_state.get("live_streaming", False):
            ok, frame = cap.read()
            if not ok or frame is None:
                st.warning("Camera stream ended or dropped a frame.")
                break

            st.session_state["last_live_frame"] = frame

            corners, _, _, _, overlay, used_fallback, _ = detect_document_contour(
                frame,
                blur_ksize=blur_ksize,
                canny_low=canny_low,
                canny_high=canny_high,
            )
            status = tracker.update(corners, used_fallback=used_fallback)
            hud_frame = draw_stability_hud(overlay, status)

            preview_slot.image(_bgr_to_rgb(hud_frame), channels="RGB", use_container_width=True)
            progress_slot.progress(
                status.progress,
                text=(
                    f"Stability: {status.stable_frames}/{status.required_frames} steady frames"
                    if status.is_valid_quad
                    else "Point camera at a document on a contrasting surface..."
                ),
            )

            if auto_capture and status.is_locked:
                st.session_state["captured_frame"] = frame.copy()
                st.session_state["live_streaming"] = False
                st.rerun()

            time.sleep(0.03)
    finally:
        cap.release()

    return None


def main() -> None:
    st.set_page_config(
        page_title="Classical CV Document Scanner",
        page_icon="📄",
        layout="wide",
    )

    st.title("📄 Classical CV Document & Receipt Scanner")
    st.caption(
        "Flatten angled documents into clean top-down scans using Gaussian Blur, "
        "Canny Edge Detection, Polygon Approximation, 4-Point Homography, and Adaptive Thresholding."
    )

    with st.sidebar:
        st.header("1. Image Source")
        source_choice = st.radio(
            "Choose input",
            (
                "Sample: Tilted Receipt",
                "Sample: CV Notes Page",
                "Upload Image",
                "Live Phone / Webcam Stream",
            ),
        )

        uploaded = None
        if source_choice == "Upload Image":
            uploaded = st.file_uploader("Upload photo (.jpg, .png, .webp)", type=["jpg", "jpeg", "png", "webp"])

        st.header("2. CV Pipeline Controls")
        mode = st.selectbox(
            "Enhancement Mode",
            options=["bw", "gray", "color", "original"],
            format_func=lambda m: {
                "bw": "Black & White (Adaptive Threshold)",
                "gray": "High-Contrast Grayscale (CLAHE)",
                "color": "Shadow-Removed Color",
                "original": "Warped Original",
            }[m],
        )
        canny_low = st.slider("Canny Low Threshold", min_value=10, max_value=200, value=50, step=5)
        canny_high = st.slider("Canny High Threshold", min_value=50, max_value=350, value=150, step=5)
        blur_ksize = st.select_slider("Gaussian Blur Kernel", options=[3, 5, 7, 9, 11], value=5)

        if mode == "bw":
            block_size = st.select_slider("Threshold Block Size", options=[11, 15, 21, 27, 35], value=21)
            c_offset = st.slider("Threshold Offset (C)", min_value=2, max_value=25, value=10)
        else:
            block_size, c_offset = 21, 10

    if source_choice == "Sample: Tilted Receipt":
        image, _ = make_synthetic_receipt()
        filename_stem = "receipt_scan"
    elif source_choice == "Sample: CV Notes Page":
        image, _ = make_synthetic_notes()
        filename_stem = "notes_scan"
    elif source_choice == "Upload Image":
        if uploaded is None:
            st.info("Upload a photo of a receipt, page, or whiteboard in the sidebar to begin.")
            return
        file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            st.error("Could not decode the uploaded image. Try a standard PNG or JPEG.")
            return
        filename_stem = Path(uploaded.name).stem + "_scan"
    else:
        image = _render_live_stream_mode(
            blur_ksize=blur_ksize,
            canny_low=canny_low,
            canny_high=canny_high,
        )
        if image is None:
            return
        filename_stem = "live_camera_scan"

    result = scan_document(
        image,
        mode=mode,
        blur_ksize=blur_ksize,
        canny_low=canny_low,
        canny_high=canny_high,
        block_size=block_size,
        c_offset=c_offset,
    )

    if result.used_fallback:
        st.warning(
            f"Exact 4-corner polygon was not found ({result.fallback_reason}). "
            "Try adjusting Canny thresholds or ensure clear contrast between paper and background."
        )
    else:
        st.success("Detected 4-corner document boundary and applied perspective transform.")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Original + Detected Corners")
        st.image(_bgr_to_rgb(result.contour_overlay), use_container_width=True)

    with col_right:
        st.subheader("Scanned Output")
        st.image(_bgr_to_rgb(result.enhanced), use_container_width=True)
        st.download_button(
            label="⬇️ Download Scanned PNG",
            data=_encode_png(result.enhanced),
            file_name=f"{filename_stem}.png",
            mime="image/png",
        )

    with st.expander("🔍 Under the Hood: Step-by-Step CV Pipeline", expanded=True):
        s1, s2, s3, s4 = st.tabs(["1. Grayscale", "2. Canny Edges", "3. Warped Top-Down", "4. Corner Coordinates"])
        with s1:
            st.image(result.gray, caption="Grayscale conversion reduces 3 color channels to 1 intensity channel.", use_container_width=True)
        with s2:
            st.image(result.edges, caption="Canny edge map + morphological closing bridges small gaps in paper edges.", use_container_width=True)
        with s3:
            st.image(_bgr_to_rgb(result.warped), caption="Perspective warp before scan enhancement.", use_container_width=True)
        with s4:
            labels = ["Top-Left (TL)", "Top-Right (TR)", "Bottom-Right (BR)", "Bottom-Left (BL)"]
            rows = [{"Corner": lbl, "X (px)": round(float(pt[0]), 1), "Y (px)": round(float(pt[1]), 1)} for lbl, pt in zip(labels, result.corners)]
            st.table(rows)


if __name__ == "__main__":
    main()
