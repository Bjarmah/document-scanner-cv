"""Reproducible quantitative benchmark and publication-grade figure generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .pipeline import enhance_scan, order_points, scan_document
from .samples import BENCHMARK_SCENES, make_synthetic_heavy_shadow


@dataclass
class SceneBenchmarkRow:
    """Measured geometry and timing metrics for one scene under one detector config."""

    scene_id: str
    label: str
    category: str
    config: str
    polygon_iou: float
    mean_corner_error_px: float
    max_corner_error_px: float
    detector_cue: str
    confidence: float
    used_fallback: bool
    latency_ms: float


def compute_polygon_iou(pred_corners: np.ndarray, true_corners: np.ndarray, shape: tuple[int, int]) -> float:
    """Compute exact rasterized quadrilateral IoU between predicted and true corners."""
    h, w = shape
    pred_mask = np.zeros((h, w), dtype=np.uint8)
    true_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(pred_mask, order_points(pred_corners).astype(np.int32), 1)
    cv2.fillConvexPoly(true_mask, order_points(true_corners).astype(np.int32), 1)

    inter = int(np.sum((pred_mask == 1) & (true_mask == 1)))
    union = int(np.sum((pred_mask == 1) | (true_mask == 1)))
    return float(inter / union) if union > 0 else 0.0


def compute_corner_errors(pred_corners: np.ndarray, true_corners: np.ndarray) -> tuple[float, float]:
    """Compute (mean_px, max_px) Euclidean corner error under canonical [TL, TR, BR, BL] matching."""
    pred = order_points(pred_corners)
    truth = order_points(true_corners)
    # Also check cyclic rotations in case a near-45-deg quad shifts TL by 1 step.
    best_dists: np.ndarray | None = None
    best_mean = float("inf")
    for shift in range(4):
        rolled = np.roll(pred, shift, axis=0)
        dists = np.linalg.norm(rolled - truth, axis=1)
        m = float(np.mean(dists))
        if m < best_mean:
            best_mean = m
            best_dists = dists
    assert best_dists is not None
    return float(np.mean(best_dists)), float(np.max(best_dists))


def evaluate_shadow_binarization() -> dict[str, float]:
    """Compare Sauvola vs. Gaussian adaptive binarization on the heavy-shadow scene.

    Measures blank-margin cleanliness (fraction of pure white pixels in a known blank
    border strip) and dark-ink retention (dark pixel ratio on the title band).
    """
    scene, true_corners = make_synthetic_heavy_shadow()
    res_sauvola = scan_document(scene, mode="sauvola", manual_corners=true_corners)
    res_bw = scan_document(scene, mode="bw", manual_corners=true_corners)

    h, w = res_sauvola.enhanced.shape[:2]
    # Top-right shadowed margin band & right margin strip (blank paper in ground truth)
    margin_slice = (slice(int(h * 0.48), int(h * 0.56)), slice(int(w * 0.12), int(w * 0.88)))
    # Header text band (contains known dark ink)
    header_slice = (slice(int(h * 0.04), int(h * 0.13)), slice(int(w * 0.06), int(w * 0.94)))

    return {
        "sauvola_margin_white_pct": round(float(np.mean(res_sauvola.enhanced[margin_slice] == 255)) * 100.0, 2),
        "adaptive_bw_margin_white_pct": round(float(np.mean(res_bw.enhanced[margin_slice] == 255)) * 100.0, 2),
        "sauvola_header_ink_pct": round(float(np.mean(res_sauvola.enhanced[header_slice] == 0)) * 100.0, 2),
        "adaptive_bw_header_ink_pct": round(float(np.mean(res_bw.enhanced[header_slice] == 0)) * 100.0, 2),
    }


def run_benchmark_suite() -> dict[str, object]:
    """Run the full 8-scene benchmark comparing fixed-Canny baseline vs. multi-cue scored detector."""
    rows: list[SceneBenchmarkRow] = []

    configs = [
        ("baseline_fixed_canny", False),
        ("multicue_scored", True),
    ]

    for spec in BENCHMARK_SCENES:
        scene, true_corners = spec.generator()
        h, w = scene.shape[:2]
        for cfg_name, use_auto in configs:
            result = scan_document(scene, mode="sauvola", auto_canny=use_auto)
            iou = compute_polygon_iou(result.corners, true_corners, (h, w))
            mean_err, max_err = compute_corner_errors(result.corners, true_corners)
            rows.append(
                SceneBenchmarkRow(
                    scene_id=spec.scene_id,
                    label=spec.label,
                    category=spec.category,
                    config=cfg_name,
                    polygon_iou=round(iou, 4),
                    mean_corner_error_px=round(mean_err, 2),
                    max_corner_error_px=round(max_err, 2),
                    detector_cue=result.detector_cue,
                    confidence=round(result.confidence, 3),
                    used_fallback=result.used_fallback,
                    latency_ms=result.timings_ms["total_ms"],
                )
            )

    def _aggregate(cfg_name: str, exclude_stress: bool) -> dict[str, float | int]:
        subset = [
            r
            for r in rows
            if r.config == cfg_name and (not exclude_stress or r.category != "Failure Mode")
        ]
        n = len(subset)
        pass_count = sum(1 for r in subset if (not r.used_fallback and r.polygon_iou >= 0.90))
        return {
            "scenes": n,
            "pass_iou_90": pass_count,
            "fallback_count": sum(1 for r in subset if r.used_fallback),
            "mean_iou": round(float(np.mean([r.polygon_iou for r in subset])), 4),
            "mean_corner_error_px": round(float(np.mean([r.mean_corner_error_px for r in subset])), 2),
            "mean_latency_ms": round(float(np.mean([r.latency_ms for r in subset])), 2),
        }

    return {
        "rows": [asdict(r) for r in rows],
        "summary_core_7": {
            "baseline_fixed_canny": _aggregate("baseline_fixed_canny", exclude_stress=True),
            "multicue_scored": _aggregate("multicue_scored", exclude_stress=True),
        },
        "summary_all_8": {
            "baseline_fixed_canny": _aggregate("baseline_fixed_canny", exclude_stress=False),
            "multicue_scored": _aggregate("multicue_scored", exclude_stress=False),
        },
        "shadow_binarization": evaluate_shadow_binarization(),
    }


def save_benchmark_report(output_path: Path | str) -> dict[str, object]:
    """Run the benchmark suite and write the structured JSON report to disk."""
    report = run_benchmark_suite()
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _fit_panel(img: np.ndarray, box_w: int, box_h: int, bg_color: tuple[int, int, int]) -> np.ndarray:
    """Letterbox an image cleanly inside (box_w, box_h) preserving aspect ratio."""
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    h, w = bgr.shape[:2]
    scale = min(box_w / float(w), box_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((box_h, box_w, 3), bg_color, dtype=np.uint8)
    x0 = (box_w - nw) // 2
    y0 = (box_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.rectangle(canvas, (x0, y0), (x0 + nw - 1, y0 + nh - 1), (196, 191, 182), 1)
    return canvas


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_pipeline_figure(output_path: Path | str) -> Path:
    """Generate a clean 4-stage archival contact sheet for README and portfolio display."""
    scene, _ = make_synthetic_heavy_shadow()
    res = scan_document(scene, mode="sauvola", auto_canny=True)
    color_scan = enhance_scan(res.warped, mode="color")

    # Warm archival paper palette (RGB for Pillow rendering)
    bg_rgb = (246, 244, 239)
    panel_bg_bgr = (232, 236, 239)
    ink_rgb = (23, 25, 28)
    muted_rgb = (90, 96, 106)
    rule_rgb = (206, 201, 192)
    accent_rgb = (158, 71, 24)  # #9E4718 burnt sienna

    panel_w, panel_h = 360, 448
    gap = 20
    pad_x, pad_top, pad_bot = 32, 86, 30
    total_w = pad_x * 2 + panel_w * 4 + gap * 3
    total_h = pad_top + panel_h + 36 + pad_bot

    canvas_rgb = np.full((total_h, total_w, 3), bg_rgb, dtype=np.uint8)
    pil_img = Image.fromarray(canvas_rgb, mode="RGB")
    draw = ImageDraw.Draw(pil_img)

    font_title = _load_font(["georgiab.ttf", "Georgia Bold.ttf", "DejaVuSerif-Bold.ttf", "segoeuib.ttf"], 23)
    font_meta = _load_font(["consola.ttf", "DejaVuSansMono.ttf", "cour.ttf"], 13)
    font_label = _load_font(["consolab.ttf", "DejaVuSansMono-Bold.ttf", "segoeuib.ttf"], 13)

    draw.text((pad_x, 22), "Perspective Document Scanner: Classical CV Pipeline", fill=ink_rgb, font=font_title)
    meta = (
        f"SCENE: HEAVY CAST SHADOW (50%)  |  CUE: {res.detector_cue.upper()}  |  "
        f"CONF: {res.confidence:.2f}  |  KAPPA(H): {res.geometry.condition_number:.1e}  |  "
        f"TIME: {res.timings_ms['total_ms']:.1f} MS"
    )
    draw.text((pad_x, 54), meta, fill=muted_rgb, font=font_meta)
    draw.line([(pad_x, 76), (total_w - pad_x, 76)], fill=rule_rgb, width=1)

    stages = [
        ("01  LOCALIZED QUAD (SHADOWED INPUT)", res.contour_overlay),
        ("02  AUTO-CANNY + MORPH CLOSE", res.edges),
        ("03  SHADOW-NORMALIZED COLOR", color_scan),
        ("04  SAUVOLA BINARIZATION", res.enhanced),
    ]

    for idx, (title, img) in enumerate(stages):
        x0 = pad_x + idx * (panel_w + gap)
        y0 = pad_top + 24
        draw.text((x0, pad_top + 2), title, fill=accent_rgb if idx == 3 else ink_rgb, font=font_label)
        panel_bgr = _fit_panel(img, panel_w, panel_h, panel_bg_bgr)
        panel_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
        pil_img.paste(Image.fromarray(panel_rgb, mode="RGB"), (x0, y0))

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(str(dest), format="PNG", optimize=True)
    return dest
