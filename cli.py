"""Command-line interface for the Classical CV Document Scanner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docscanner import (  # noqa: E402
    generate_pipeline_figure,
    save_benchmark_report,
    save_pdf,
    scan_document,
)
from docscanner.samples import generate_sample_files  # noqa: E402

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Perspective Document & Receipt Scanner using Classical Computer Vision.",
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="One or more input image paths, or a directory of images for batch scanning.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output/scanned.png",
        help="Output file path (.png/.jpg/.pdf) or directory for batch mode.",
    )
    parser.add_argument(
        "--mode",
        choices=("sauvola", "bw", "gray", "color", "original"),
        default="sauvola",
        help="Scan enhancement mode (default: sauvola).",
    )
    parser.add_argument(
        "--aspect",
        choices=("auto", "a4", "letter", "receipt"),
        default="auto",
        help="Output aspect ratio constraint (default: auto).",
    )
    parser.add_argument(
        "--manual-canny",
        action="store_true",
        help="Disable multi-cue auto detection and use explicit --canny-low / --canny-high.",
    )
    parser.add_argument("--canny-low", type=int, default=50, help="Lower Canny hysteresis threshold.")
    parser.add_argument("--canny-high", type=int, default=150, help="Upper Canny hysteresis threshold.")
    parser.add_argument("--blur", type=int, default=5, help="Gaussian blur kernel size (odd integer).")
    parser.add_argument("--pdf", help="Optional path to export all scanned pages as a single multi-page PDF.")
    parser.add_argument("--json-metrics", help="Write structured geometry and timing telemetry to JSON.")
    parser.add_argument(
        "--save-steps",
        action="store_true",
        help="Save intermediate CV stages (gray, text_suppressed, edges, contour, warped) beside the output.",
    )
    parser.add_argument(
        "--init-samples",
        action="store_true",
        help="Generate synthetic sample images inside samples/ and exit.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the 8-scene ground-truth benchmark suite and print a comparison table.",
    )
    parser.add_argument(
        "--benchmark-out",
        default="output/benchmark_summary.json",
        help="JSON output path when running --benchmark.",
    )
    parser.add_argument(
        "--figure",
        help="Generate the 4-stage pipeline contact sheet PNG at this path and exit.",
    )
    return parser


def _expand_inputs(raw_inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in raw_inputs:
        p = Path(item)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in _IMAGE_EXTS:
                    paths.append(child)
        else:
            paths.append(p)
    return paths


def _print_benchmark_table(report: dict[str, object]) -> None:
    rows = report["rows"]  # type: ignore[assignment]
    mc_rows = [r for r in rows if r["config"] == "multicue_scored"]
    bl_map = {r["scene_id"]: r for r in rows if r["config"] == "baseline_fixed_canny"}

    header = f"{'Scene':26s} {'Base IoU':>9s} {'Multi IoU':>10s} {'MCE (px)':>9s} {'Cue':18s} {'ms':>7s}"
    print(header)
    print("-" * len(header))
    for r in mc_rows:
        b = bl_map[r["scene_id"]]
        print(
            f"{r['scene_id']:26s} {b['polygon_iou']:9.4f} {r['polygon_iou']:10.4f} "
            f"{r['mean_corner_error_px']:9.2f} {r['detector_cue']:18s} {r['latency_ms']:7.1f}"
        )

    s7 = report["summary_core_7"]  # type: ignore[index]
    print("-" * len(header))
    print(
        f"Core 7 summary | Baseline: {s7['baseline_fixed_canny']['pass_iou_90']}/7 "
        f"(IoU {s7['baseline_fixed_canny']['mean_iou']:.4f}, MCE {s7['baseline_fixed_canny']['mean_corner_error_px']:.2f} px) | "
        f"Multi-Cue: {s7['multicue_scored']['pass_iou_90']}/7 "
        f"(IoU {s7['multicue_scored']['mean_iou']:.4f}, MCE {s7['multicue_scored']['mean_corner_error_px']:.2f} px)"
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.init_samples:
        created = generate_sample_files(PROJECT_ROOT / "samples")
        for path in created:
            print(f"Generated sample: {path}")
        return 0

    if args.figure:
        out = generate_pipeline_figure(args.figure)
        print(f"Generated pipeline figure: {out}")
        return 0

    if args.benchmark:
        report = save_benchmark_report(args.benchmark_out)
        _print_benchmark_table(report)
        print(f"Saved benchmark JSON to {args.benchmark_out}")
        return 0

    input_paths = _expand_inputs(args.inputs)
    if not input_paths:
        parser.error("Provide one or more input image paths/folders, or pass --init-samples / --benchmark.")

    auto_canny = not bool(args.manual_canny)
    scanned_pages = []
    metrics_records = []
    output_arg = Path(args.output)
    is_batch = len(input_paths) > 1 or (output_arg.exists() and output_arg.is_dir())

    for img_path in input_paths:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Error: Could not read image at {img_path}", file=sys.stderr)
            return 1

        result = scan_document(
            image,
            mode=args.mode,
            blur_ksize=args.blur,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
            auto_canny=auto_canny,
            page_aspect=args.aspect,
        )
        scanned_pages.append(result.enhanced)

        if is_batch:
            out_dir = output_arg if output_arg.suffix == "" else output_arg.parent
            out_path = out_dir / f"{img_path.stem}_scan.png"
        else:
            out_path = output_arg

        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".pdf" and not is_batch:
            save_pdf([result.enhanced], out_path)
        else:
            cv2.imwrite(str(out_path), result.enhanced)

        print(
            f"Saved {out_path} [cue={result.detector_cue}, conf={result.confidence:.2f}, "
            f"time={result.timings_ms['total_ms']:.1f}ms]"
        )

        if args.save_steps:
            stem = out_path.stem
            step_dir = out_path.parent
            cv2.imwrite(str(step_dir / f"{stem}_1_gray.png"), result.gray)
            cv2.imwrite(str(step_dir / f"{stem}_2_morph.png"), result.text_suppressed)
            cv2.imwrite(str(step_dir / f"{stem}_3_edges.png"), result.edges)
            cv2.imwrite(str(step_dir / f"{stem}_4_contour.png"), result.contour_overlay)
            cv2.imwrite(str(step_dir / f"{stem}_5_warped.png"), result.warped)

        metrics_records.append(
            {
                "input": str(img_path),
                "output": str(out_path),
                "detector_cue": result.detector_cue,
                "confidence": round(result.confidence, 4),
                "used_fallback": result.used_fallback,
                "fallback_reason": result.fallback_reason,
                "corners_px": result.corners.round(2).tolist(),
                "homography": result.geometry.homography.tolist(),
                "condition_number": result.geometry.condition_number,
                "interior_angles_deg": [round(a, 2) for a in result.geometry.interior_angles_deg],
                "sharpness_var": round(result.sharpness_var, 2),
                "timings_ms": result.timings_ms,
            }
        )

    if args.pdf:
        pdf_path = save_pdf(scanned_pages, args.pdf)
        print(f"Exported {len(scanned_pages)}-page PDF to {pdf_path}")

    if args.json_metrics:
        mpath = Path(args.json_metrics)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(metrics_records, indent=2), encoding="utf-8")
        print(f"Saved telemetry JSON to {mpath}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
