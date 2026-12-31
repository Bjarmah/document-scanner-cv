"""Interactive Classical CV Document Scanner workbench (Streamlit)."""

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
    compute_sharpness,
    detect_document,
    draw_stability_hud,
    enhance_scan,
    export_pdf_bytes,
    open_capture,
    run_benchmark_suite,
    scan_document,
)
from docscanner.samples import BENCHMARK_SCENES  # noqa: E402

_ARCHIVAL_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&display=swap');

  .block-container {
    padding-top: 2.8rem;
    padding-bottom: 2.4rem;
    max-width: 1320px;
  }

  #MainMenu, footer, [data-testid="stDeployButton"] { visibility: hidden; }

  .doc-header {
    border-bottom: 1.5px solid #17191C;
    padding-bottom: 0.75rem;
    margin-bottom: 1.15rem;
  }
  .doc-kicker {
    font-family: 'IBM Plex Mono', Consolas, monospace;
    font-size: 0.74rem;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #9E4718;
    margin-bottom: 0.25rem;
  }
  h1.doc-title {
    font-family: Georgia, 'Times New Roman', serif !important;
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    color: #17191C !important;
    line-height: 1.18 !important;
    padding: 0 !important;
    margin: 0 !important;
  }
  .doc-subtitle {
    font-size: 0.90rem;
    color: #4D535E;
    margin-top: 0.32rem;
    max-width: 82ch;
  }

  .telemetry-strip {
    display: grid;
    grid-template-columns: repeat(6, minmax(110px, 1fr));
    border: 1px solid #D3CDC2;
    background: #FFFFFF;
    margin-bottom: 1.1rem;
  }
  .telemetry-cell {
    padding: 0.55rem 0.75rem;
    border-right: 1px solid #E5E0D6;
  }
  .telemetry-cell:last-child { border-right: none; }
  .telemetry-label {
    font-family: 'IBM Plex Mono', Consolas, monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6B707A;
  }
  .telemetry-value {
    font-family: 'IBM Plex Mono', Consolas, monospace;
    font-size: 0.92rem;
    font-weight: 600;
    color: #17191C;
    margin-top: 0.16rem;
  }
  .telemetry-value.warn { color: #9E4718; }

  .panel-label {
    font-family: 'IBM Plex Mono', Consolas, monospace;
    font-size: 0.74rem;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #17191C;
    border-bottom: 1px solid #D3CDC2;
    padding-bottom: 0.32rem;
    margin-bottom: 0.65rem;
  }
  .panel-label span { color: #9E4718; margin-right: 0.45rem; }

  .sidebar-section {
    font-family: 'IBM Plex Mono', Consolas, monospace;
    font-size: 0.72rem;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #9E4718;
    border-bottom: 1px solid #CFC9BC;
    padding-bottom: 0.25rem;
    margin: 0.85rem 0 0.55rem 0;
  }

  .matrix-box {
    font-family: 'IBM Plex Mono', Consolas, monospace;
    font-size: 0.82rem;
    background: #FFFFFF;
    border: 1px solid #D3CDC2;
    padding: 0.75rem 0.9rem;
    line-height: 1.55;
    color: #17191C;
    white-space: pre;
    overflow-x: auto;
  }

  div[data-testid="stSidebar"] {
    border-right: 1px solid #D3CDC2;
  }

  @media (max-width: 900px) {
    .telemetry-strip { grid-template-columns: repeat(3, minmax(100px, 1fr)); }
  }
</style>
"""

_ENHANCE_LABELS = {
    "sauvola": "Sauvola (2000)",
    "bw": "Adaptive Gaussian B&W",
    "gray": "CLAHE Grayscale",
    "color": "Shadow-Normalized Color",
    "original": "Raw Perspective Warp",
}

_ASPECT_LABELS = {
    "auto": "Auto (Quad Edge Ratio)",
    "a4": "ISO A4 (1 : 1.414)",
    "letter": "US Letter (8.5 : 11)",
    "receipt": "Receipt Strip (80 : 150)",
}


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode output PNG.")
    return buf.tobytes()


@st.cache_data(show_spinner=False)
def _cached_benchmark() -> dict[str, object]:
    return run_benchmark_suite()


def _render_live_stream_mode(
    *,
    blur_ksize: int,
    canny_low: int,
    canny_high: int,
    auto_canny: bool,
) -> np.ndarray | None:
    st.session_state.setdefault("live_streaming", False)
    st.session_state.setdefault("captured_frame", None)
    st.session_state.setdefault("last_live_frame", None)

    with st.sidebar:
        st.markdown('<div class="sidebar-section">Live Stream</div>', unsafe_allow_html=True)
        camera_source = st.text_input(
            "Stream URL or Webcam Index",
            value="0",
            help=(
                "Enter '0' or '1' for a USB/virtual webcam (DroidCam, Iriun, Camo), "
                "or an IP stream URL such as http://192.168.0.100:8080/video."
            ),
        )
        auto_capture = st.checkbox("Auto-capture on steady sharp lock", value=True)
        required_frames = st.slider("Steady frames to lock", min_value=3, max_value=20, value=8)
        min_sharpness = st.slider("Minimum focus variance", min_value=0, max_value=250, value=40, step=10)

    captured = st.session_state["captured_frame"]
    if captured is not None:
        if st.button("Discard frame and resume live stream"):
            st.session_state["captured_frame"] = None
            st.session_state["live_streaming"] = True
            st.rerun()
        return captured

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Start Live Stream", use_container_width=True):
            st.session_state["live_streaming"] = True
    with c2:
        if st.button("Capture Frame", use_container_width=True):
            st.session_state["live_streaming"] = False
            if st.session_state["last_live_frame"] is not None:
                st.session_state["captured_frame"] = st.session_state["last_live_frame"]
                st.rerun()
    with c3:
        if st.button("Stop Stream", use_container_width=True):
            st.session_state["live_streaming"] = False

    if not st.session_state["live_streaming"]:
        st.info(
            "Specify a webcam index (`0`) or phone IP stream URL (`http://<phone-ip>:8080/video`) "
            "in the sidebar, then select Start Live Stream."
        )
        return None

    preview_slot = st.empty()
    progress_slot = st.empty()
    tracker = CornerStabilityTracker(required_frames=required_frames, min_sharpness=float(min_sharpness))

    try:
        cap = open_capture(camera_source)
    except (ConnectionError, ValueError) as exc:
        st.session_state["live_streaming"] = False
        st.error(
            f"Could not connect to camera source `{camera_source}`: {exc}. "
            "Verify that phone and host share a network or test webcam index `0`."
        )
        return None

    try:
        while st.session_state.get("live_streaming", False):
            ok, frame = cap.read()
            if not ok or frame is None:
                st.warning("Camera stream ended or dropped a frame.")
                break

            st.session_state["last_live_frame"] = frame
            t0 = time.perf_counter()
            det = detect_document(
                frame,
                target_height=480,
                blur_ksize=blur_ksize,
                canny_low=canny_low,
                canny_high=canny_high,
                auto_canny=auto_canny,
            )
            sharp = compute_sharpness(det.gray)
            status = tracker.update(det.corners, used_fallback=det.used_fallback, sharpness_var=sharp)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            hud_frame = draw_stability_hud(det.contour_overlay, status, latency_ms=elapsed_ms)

            preview_slot.image(_bgr_to_rgb(hud_frame), channels="RGB", use_container_width=True)
            progress_slot.progress(
                status.progress,
                text=(
                    f"Stability {status.stable_frames}/{status.required_frames} | Focus variance {sharp:.0f}"
                    if status.is_valid_quad
                    else "Searching for a four-corner document boundary..."
                ),
            )

            if auto_capture and status.is_locked:
                st.session_state["captured_frame"] = frame.copy()
                st.session_state["live_streaming"] = False
                st.rerun()

            time.sleep(0.025)
    finally:
        cap.release()

    return None


def _render_manual_corner_controls(
    source_key: str,
    auto_corners: np.ndarray,
    img_w: int,
    img_h: int,
) -> np.ndarray | None:
    """Provide normalized [0, 1] corner sliders initialized from automatic detection."""
    use_manual = st.sidebar.checkbox("Override detected corners manually", value=False)
    if not use_manual:
        return None

    state_key = f"manual_norm_{source_key}"
    auto_norm = np.column_stack([auto_corners[:, 0] / max(img_w - 1, 1), auto_corners[:, 1] / max(img_h - 1, 1)])
    auto_norm = np.clip(auto_norm, 0.0, 1.0)

    if state_key not in st.session_state:
        st.session_state[state_key] = auto_norm.tolist()

    if st.sidebar.button("Reset to auto corners", use_container_width=True):
        st.session_state[state_key] = auto_norm.tolist()
        for idx in range(4):
            st.session_state[f"{state_key}_x_{idx}"] = float(auto_norm[idx, 0])
            st.session_state[f"{state_key}_y_{idx}"] = float(auto_norm[idx, 1])

    labels = ("TL", "TR", "BR", "BL")
    pts = np.zeros((4, 2), dtype=np.float32)
    stored = st.session_state[state_key]
    for idx, lbl in enumerate(labels):
        col_x, col_y = st.sidebar.columns(2)
        with col_x:
            nx = st.number_input(
                f"{lbl} X",
                min_value=0.0,
                max_value=1.0,
                value=float(stored[idx][0]),
                step=0.01,
                format="%.3f",
                key=f"{state_key}_x_{idx}",
            )
        with col_y:
            ny = st.number_input(
                f"{lbl} Y",
                min_value=0.0,
                max_value=1.0,
                value=float(stored[idx][1]),
                step=0.01,
                format="%.3f",
                key=f"{state_key}_y_{idx}",
            )
        pts[idx, 0] = nx * (img_w - 1)
        pts[idx, 1] = ny * (img_h - 1)

    return pts


def main() -> None:
    st.set_page_config(
        page_title="Perspective Document Scanner",
        layout="wide",
    )
    st.markdown(_ARCHIVAL_CSS, unsafe_allow_html=True)
    st.session_state.setdefault("pdf_queue", [])

    st.markdown(
        """
        <div class="doc-header">
          <div class="doc-kicker">Classical Computer Vision Workbench</div>
          <h1 class="doc-title">Perspective Document &amp; Receipt Scanner</h1>
          <div class="doc-subtitle">
            Deterministic zero-GPU rectification pipeline: morphological text suppression, multi-cue
            quadrilateral scoring (auto-Canny, log-Otsu, CIELAB chroma), 4-point projective homography,
            and Sauvola local binarization.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    scene_by_id = {spec.scene_id: spec for spec in BENCHMARK_SCENES}

    with st.sidebar:
        st.markdown('<div class="sidebar-section">01 / Input Source</div>', unsafe_allow_html=True)
        source_mode = st.radio(
            "Input mode",
            ("Built-in Benchmark Scene", "Upload Image", "Live Phone / Webcam Stream"),
            label_visibility="collapsed",
        )

        selected_scene_id = "heavy_cast_shadow"
        uploaded = None
        if source_mode == "Built-in Benchmark Scene":
            selected_scene_id = st.selectbox(
                "Synthetic ground-truth scene",
                options=[spec.scene_id for spec in BENCHMARK_SCENES],
                index=4,  # Heavy Cast Shadow (50%)
                format_func=lambda sid: scene_by_id[sid].label,
            )
            st.caption(scene_by_id[selected_scene_id].description)
        elif source_mode == "Upload Image":
            uploaded = st.file_uploader(
                "Document photo (.jpg, .png, .webp)",
                type=["jpg", "jpeg", "png", "webp"],
            )

        st.markdown('<div class="sidebar-section">02 / Localization &amp; Geometry</div>', unsafe_allow_html=True)
        detector_mode = st.radio(
            "Boundary detector",
            ("Auto Multi-Cue (Scored)", "Manual Canny Thresholds"),
        )
        auto_canny = detector_mode == "Auto Multi-Cue (Scored)"

        blur_ksize = st.select_slider("Gaussian blur kernel", options=[3, 5, 7, 9, 11], value=5)
        if not auto_canny:
            canny_low = st.slider("Canny low threshold", min_value=10, max_value=200, value=50, step=5)
            canny_high = st.slider("Canny high threshold", min_value=40, max_value=320, value=150, step=5)
        else:
            canny_low, canny_high = 50, 150

        page_aspect = st.selectbox(
            "Rectified aspect ratio",
            options=["auto", "a4", "letter", "receipt"],
            format_func=lambda k: _ASPECT_LABELS[k],
        )

        st.markdown('<div class="sidebar-section">03 / Scan Enhancement</div>', unsafe_allow_html=True)
        mode = st.selectbox(
            "Enhancement pipeline",
            options=["sauvola", "bw", "gray", "color", "original"],
            format_func=lambda m: _ENHANCE_LABELS[m],
        )
        if mode == "sauvola":
            block_size = st.select_slider("Sauvola window size", options=[15, 21, 25, 31, 41], value=25)
            sauvola_k = st.slider("Sauvola sensitivity (k)", min_value=0.05, max_value=0.50, value=0.20, step=0.05)
            c_offset = 10
        elif mode == "bw":
            block_size = st.select_slider("Adaptive block size", options=[11, 15, 21, 27, 35], value=21)
            c_offset = st.slider("Adaptive offset (C)", min_value=2, max_value=25, value=10)
            sauvola_k = 0.20
        else:
            block_size, c_offset, sauvola_k = 25, 10, 0.20

    # Load selected image
    if source_mode == "Built-in Benchmark Scene":
        spec = scene_by_id[selected_scene_id]
        image, _ = spec.generator()
        filename_stem = f"{spec.scene_id}_scan"
        source_key = f"scene_{spec.scene_id}"
    elif source_mode == "Upload Image":
        if uploaded is None:
            st.info("Upload a photo of a document, receipt, or printed page in the sidebar to begin.")
            return
        file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            st.error("Could not decode the uploaded image. Provide a valid PNG, JPEG, or WebP file.")
            return
        filename_stem = f"{Path(uploaded.name).stem}_scan"
        source_key = f"upload_{uploaded.name}_{image.shape[0]}x{image.shape[1]}"
    else:
        image = _render_live_stream_mode(
            blur_ksize=blur_ksize,
            canny_low=canny_low,
            canny_high=canny_high,
            auto_canny=auto_canny,
        )
        if image is None:
            return
        filename_stem = "live_camera_scan"
        source_key = "live_capture"

    # Run initial detection so manual corner inputs initialize from actual auto corners
    base_result = scan_document(
        image,
        mode=mode,
        blur_ksize=blur_ksize,
        canny_low=canny_low,
        canny_high=canny_high,
        auto_canny=auto_canny,
        block_size=block_size,
        c_offset=c_offset,
        sauvola_k=sauvola_k,
        page_aspect=page_aspect,
    )

    manual_corners = _render_manual_corner_controls(
        source_key=source_key,
        auto_corners=base_result.corners,
        img_w=image.shape[1],
        img_h=image.shape[0],
    )

    result = (
        scan_document(
            image,
            mode=mode,
            blur_ksize=blur_ksize,
            canny_low=canny_low,
            canny_high=canny_high,
            auto_canny=auto_canny,
            block_size=block_size,
            c_offset=c_offset,
            sauvola_k=sauvola_k,
            page_aspect=page_aspect,
            manual_corners=manual_corners,
        )
        if manual_corners is not None
        else base_result
    )

    # Compact monospace telemetry strip
    geom = result.geometry
    warn_cls = " warn" if result.used_fallback else ""
    st.markdown(
        f"""
        <div class="telemetry-strip">
          <div class="telemetry-cell">
            <div class="telemetry-label">Detector Cue</div>
            <div class="telemetry-value{warn_cls}">{result.detector_cue}</div>
          </div>
          <div class="telemetry-cell">
            <div class="telemetry-label">Quad Score / N</div>
            <div class="telemetry-value{warn_cls}">{result.confidence:.3f} / {result.candidate_count}</div>
          </div>
          <div class="telemetry-cell">
            <div class="telemetry-label">Page Area</div>
            <div class="telemetry-value">{geom.area_ratio * 100.0:.1f}%</div>
          </div>
          <div class="telemetry-cell">
            <div class="telemetry-label">Foreshorten X / Y</div>
            <div class="telemetry-value">{geom.foreshortening_x:.2f} / {geom.foreshortening_y:.2f}</div>
          </div>
          <div class="telemetry-cell">
            <div class="telemetry-label">Focus Var</div>
            <div class="telemetry-value">{result.sharpness_var:.0f}</div>
          </div>
          <div class="telemetry-cell">
            <div class="telemetry-label">Total Latency</div>
            <div class="telemetry-value">{result.timings_ms['total_ms']:.1f} ms</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.used_fallback:
        st.warning(
            f"No valid 4-corner quadrilateral passed geometric scoring ({result.fallback_reason}). "
            "Enable 'Override detected corners manually' in the sidebar or adjust Canny thresholds."
        )

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.markdown('<div class="panel-label"><span>01</span>Source &amp; Localized Quadrilateral</div>', unsafe_allow_html=True)
        st.image(_bgr_to_rgb(result.contour_overlay), use_container_width=True)

    with col_right:
        st.markdown(
            f'<div class="panel-label"><span>02</span>Rectified Scan ({_ENHANCE_LABELS[mode]})</div>',
            unsafe_allow_html=True,
        )
        st.image(_bgr_to_rgb(result.enhanced), use_container_width=True)

        dl_col1, dl_col2, dl_col3 = st.columns(3)
        with dl_col1:
            st.download_button(
                label="Save PNG",
                data=_encode_png(result.enhanced),
                file_name=f"{filename_stem}.png",
                mime="image/png",
                use_container_width=True,
            )
        with dl_col2:
            if st.button("Queue PDF", use_container_width=True):
                st.session_state["pdf_queue"].append(result.enhanced.copy())
        with dl_col3:
            queue = st.session_state["pdf_queue"]
            if queue:
                st.download_button(
                    label=f"Export PDF ({len(queue)})",
                    data=export_pdf_bytes(queue),
                    file_name="scanned_bundle.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.download_button(
                    label="Export PDF",
                    data=export_pdf_bytes([result.enhanced]),
                    file_name=f"{filename_stem}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

        if st.session_state["pdf_queue"]:
            if st.button("Clear PDF Queue", type="secondary"):
                st.session_state["pdf_queue"] = []
                st.rerun()

    # Diagnostic inspection tabs
    tab_stages, tab_geom, tab_compare, tab_bench = st.tabs(
        ["Pipeline Stages", "Homography & Geometry", "Enhancement Comparison", "8-Scene Benchmark"]
    )

    with tab_stages:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.image(result.gray, caption="1. Resized Grayscale", use_container_width=True)
        with c2:
            st.image(result.text_suppressed, caption="2. Morph Text-Suppressed", use_container_width=True)
        with c3:
            c_lo, c_hi = result.canny_thresholds
            st.image(result.edges, caption=f"3. Canny ({c_lo}, {c_hi}) + Morph Close", use_container_width=True)
        with c4:
            st.image(_bgr_to_rgb(result.warped), caption="4. Projective Warp (Bicubic)", use_container_width=True)

    with tab_geom:
        g_left, g_right = st.columns(2, gap="large")
        with g_left:
            st.caption("Projective Homography Matrix H (src -> rectified dst)")
            H = geom.homography
            mat_text = "\n".join(
                f"[ {H[r, 0]:>12.5e}  {H[r, 1]:>12.5e}  {H[r, 2]:>12.5e} ]" for r in range(3)
            )
            st.markdown(f'<div class="matrix-box">{mat_text}</div>', unsafe_allow_html=True)
            st.caption(
                f"Condition number kappa(H): {geom.condition_number:.3e} | "
                f"Rectified size: {geom.output_size[0]} x {geom.output_size[1]} px | "
                f"Stage times (ms): detect {result.timings_ms['detect_ms']}, "
                f"warp {result.timings_ms['warp_ms']}, enhance {result.timings_ms['enhance_ms']}"
            )
        with g_right:
            labels = ("Top-Left (TL)", "Top-Right (TR)", "Bottom-Right (BR)", "Bottom-Left (BL)")
            side_labels = ("Top", "Right", "Bottom", "Left")
            rows = [
                {
                    "Corner": lbl,
                    "X (px)": round(float(pt[0]), 1),
                    "Y (px)": round(float(pt[1]), 1),
                    "Angle (deg)": round(float(ang), 1),
                    "Edge (px)": f"{slbl}: {slen:.1f}",
                }
                for lbl, pt, ang, slbl, slen in zip(
                    labels, result.corners, geom.interior_angles_deg, side_labels, geom.side_lengths_px
                )
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

    with tab_compare:
        comp_modes = [
            ("sauvola", "Sauvola (2000)"),
            ("bw", "Gaussian Adaptive B&W"),
            ("gray", "CLAHE Grayscale"),
            ("color", "Shadow-Normalized Color"),
        ]
        cols = st.columns(4)
        for col, (cmode, clabel) in zip(cols, comp_modes):
            out = enhance_scan(
                result.warped,
                mode=cmode,  # type: ignore[arg-type]
                block_size=block_size,
                c_offset=c_offset,
                sauvola_k=sauvola_k,
            )
            with col:
                st.image(_bgr_to_rgb(out), caption=clabel, use_container_width=True)

    with tab_bench:
        report = _cached_benchmark()
        s_core = report["summary_core_7"]  # type: ignore[index]
        b_core = s_core["baseline_fixed_canny"]
        m_core = s_core["multicue_scored"]
        st.caption(
            f"Core 7 scenes (excluding intentional white-on-white limit): "
            f"Multi-Cue Scored passes {m_core['pass_iou_90']}/7 (mean IoU {m_core['mean_iou']:.4f}, "
            f"mean corner error {m_core['mean_corner_error_px']:.2f} px) vs. Fixed Canny (50/150) "
            f"{b_core['pass_iou_90']}/7 (mean IoU {b_core['mean_iou']:.4f}, "
            f"mean corner error {b_core['mean_corner_error_px']:.2f} px)."
        )
        rows = report["rows"]  # type: ignore[assignment]
        mc_rows = [r for r in rows if r["config"] == "multicue_scored"]
        bl_by_id = {r["scene_id"]: r for r in rows if r["config"] == "baseline_fixed_canny"}
        table = [
            {
                "Scene": r["label"],
                "Category": r["category"],
                "Baseline IoU": bl_by_id[r["scene_id"]]["polygon_iou"],
                "Multi-Cue IoU": r["polygon_iou"],
                "Corner Err (px)": r["mean_corner_error_px"],
                "Winning Cue": r["detector_cue"],
                "Time (ms)": r["latency_ms"],
            }
            for r in mc_rows
        ]
        st.dataframe(table, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
