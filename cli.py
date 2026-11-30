"""Command-line interface for the Classical CV Document Scanner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from docscanner import scan_document  # noqa: E402
from docscanner.samples import generate_sample_files  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Perspective Document & Receipt Scanner using Classical Computer Vision.",
    )
    parser.add_argument("input", nargs="?", help="Path to the input document image.")
    parser.add_argument("-o", "--output", default="output/scanned.png", help="Output path for the scanned image.")
    parser.add_argument(
        "--mode",
        choices=("bw", "gray", "color", "original"),
        default="bw",
        help="Scan enhancement mode (default: bw).",
    )
    parser.add_argument("--canny-low", type=int, default=50, help="Lower Canny hysteresis threshold.")
    parser.add_argument("--canny-high", type=int, default=150, help="Upper Canny hysteresis threshold.")
    parser.add_argument("--blur", type=int, default=5, help="Gaussian blur kernel size (odd integer).")
    parser.add_argument(
        "--save-steps",
        action="store_true",
        help="Also save intermediate CV stages (edges, contour_overlay, warped) alongside the output.",
    )
    parser.add_argument(
        "--init-samples",
        action="store_true",
        help="Generate synthetic sample images inside samples/ and exit.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.init_samples:
        created = generate_sample_files(PROJECT_ROOT / "samples")
        for path in created:
            print(f"Generated sample: {path}")
        return 0

    if not args.input:
        parser.error("Provide an input image path, or pass --init-samples.")

    input_path = Path(args.input)
    image = cv2.imread(str(input_path))
    if image is None:
        print(f"Error: Could not read image at {input_path}", file=sys.stderr)
        return 1

    result = scan_document(
        image,
        mode=args.mode,
        blur_ksize=args.blur,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), result.enhanced)

    status = "fallback (" + str(result.fallback_reason) + ")" if result.used_fallback else "4-point contour"
    print(f"Saved scanned document to {output_path} [{status}]")

    if args.save_steps:
        stem = output_path.stem
        step_dir = output_path.parent
        cv2.imwrite(str(step_dir / f"{stem}_1_gray.png"), result.gray)
        cv2.imwrite(str(step_dir / f"{stem}_2_edges.png"), result.edges)
        cv2.imwrite(str(step_dir / f"{stem}_3_contour.png"), result.contour_overlay)
        cv2.imwrite(str(step_dir / f"{stem}_4_warped.png"), result.warped)
        print(f"Saved intermediate CV pipeline stages to {step_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
