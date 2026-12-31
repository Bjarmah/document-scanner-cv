# Perspective Document & Receipt Scanner

A deterministic, zero-GPU classical computer vision system that localizes angled pages and receipts, rectifies perspective distortion via a 4-point projective homography, and normalizes uneven illumination or cast shadows. Built with OpenCV, NumPy, Pillow, and Streamlit, with a native OpenCV live camera interface, batch CLI with multi-page PDF export, and a reproducible 8-scene ground-truth benchmark.

![Classical CV pipeline on a 50% cast-shadow document scene](assets/demo_pipeline.png)

## Pipeline Architecture

1. **Scale-Preserving Preprocessing & Morphological Text Suppression**
   Resizes the working copy to a bounded height while retaining the exact scale ratio so the final warp executes at full source resolution. Applies elliptical morphological closing (`cv2.MORPH_CLOSE`) to erase interior dark text strokes while keeping the outer paper boundary intact.
2. **Multi-Cue Candidate Extraction (`detect_document`)**
   Extracts convex quadrilateral candidates (testing both raw contours and their convex hulls via Ramer–Douglas–Peucker polygon approximation) from three complementary classical cues:
   - **Auto-Canny Edge Map:** Hysteresis bounds derived from the 88th percentile of nonzero Sobel gradient magnitudes, followed by morphological closing.
   - **Homomorphic Log-Luminance Otsu Mask:** Compresses multiplicative shadow attenuation (`log(1 + I)`) before Otsu thresholding.
   - **CIELAB Neutral-Chroma Mask:** Separates neutral paper from isoluminant colored or wooden desks via color-opponent chroma distance $\sqrt{(a - 128)^2 + (b - 128)^2}$.
   In manual mode (`--manual-canny` or the Streamlit manual selector), only the user-specified Canny thresholds run so threshold sensitivity can be inspected directly.
3. **Geometric Quadrilateral Scoring & Safe Fallback**
   Every candidate quad is filtered by area bounds (`0.06` to `0.97`), frame-border rejection, and interior angles (`35°` to `145°`), then ranked by a weighted score combining perimeter gradient support (`0.46`, including weakest-edge support), area coverage (`0.24`), angle regularity (`0.16`), and contour solidity (`0.14`). When no quad qualifies, `minAreaRect` is accepted only for plausible page-sized solid contours; otherwise the pipeline falls back safely to the uncropped frame.
4. **Rotation-Safe Corner Ordering & Projective Homography**
   Orders `[TL, TR, BR, BL]` by sorting vertices clockwise around their centroid with `atan2` (avoiding the standard `x+y`/`y-x` duplicate-vertex collapse near 45° rotations). Solves the 3×3 projective matrix `H` via `cv2.getPerspectiveTransform`, warps with bicubic interpolation (`cv2.INTER_CUBIC`), and logs the matrix condition number $\kappa(H)$, foreshortening ratios, interior angles, and Laplacian focus variance.
5. **Scan Enhancement & PDF Export**
   - `sauvola`: Vectorized Sauvola & Pietikäinen (2000) local adaptive binarization using box-filter local mean and standard deviation: $T(x,y) = \mu(x,y)\left[1 + k\left(\frac{\sigma(x,y)}{R} - 1\right)\right]$.
   - `bw`: Gaussian adaptive thresholding (`cv2.ADAPTIVE_THRESH_GAUSSIAN_C`).
   - `gray`: CLAHE local contrast enhancement.
   - `color`: Resolution-scaled morphological closing background estimate with per-channel illumination division (removes cast shadows while preserving ink color).
   - `original`: Raw perspective-rectified crop.
   Scanned pages export directly to PNG or multi-page PDF via Pillow.

## Quantitative Evaluation (8-Scene Synthetic Benchmark)

Reproduce the table below with `python cli.py --benchmark` (deterministic seeded scenes with exact ground-truth corners in `src/docscanner/samples.py`, evaluated by `src/docscanner/benchmark.py`):

| Scene | Category | Fixed Canny (50/150) IoU | Multi-Cue Scored IoU | Multi-Cue MCE (px) | Winning Cue |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `clean_receipt` | Standard | 0.9957 | 0.9959 | 1.08 | `canny_edge` |
| `notes_color` | Standard | 0.9970 | 0.9970 | 0.47 | `canny_edge` |
| `steep_perspective` | Geometry | 0.9932 | 0.9932 | 1.22 | `canny_edge` |
| `rotated_42deg` | Geometry | 0.9906 | 0.9919 | 2.12 | `canny_edge` |
| `heavy_cast_shadow` | Illumination | 0.9941 | 0.9948 | 1.13 | `canny_edge` |
| `low_contrast_desk` | Illumination | 0.4455 *(fallback)* | 0.9928 | 1.67 | `lab_chroma` |
| `cluttered_desk` | Background | 0.9929 | 0.9950 | 0.67 | `canny_edge` |
| `white_on_white_stress` | Failure Mode | 0.4510 *(fallback)* | 0.1580 | 311.84 | `canny_edge` *(inner box)* |

- **Core 7 scenes (excluding intentional failure-mode stress scene):** Multi-Cue Scored passes **7/7** at IoU ≥ 0.90 (mean IoU **0.9944**, mean corner error **1.19 px**) vs. Fixed Canny (50/150) at **6/7** (mean IoU **0.9156**, mean corner error **34.44 px**).
- **Heavy-shadow binarization check (`heavy_cast_shadow`, ground-truth corners):** Sauvola achieves **99.97%** pure-white blank-margin cleanliness and **15.52%** header ink retention, vs. Gaussian adaptive B&W at **99.93%** and **14.97%**.

## Project Layout

```text
Document_Scanner/
├── .streamlit/config.toml    # Archival light theme tokens
├── app.py                    # Interactive Streamlit workbench (telemetry, manual corners, PDF queue, benchmark)
├── cli.py                    # Single/batch CLI, multi-page PDF export, telemetry JSON, benchmark runner
├── live.py                   # High-FPS OpenCV live scanner with focus-gated auto-capture
├── assets/demo_pipeline.png  # 4-stage pipeline contact sheet generated from benchmark code
├── samples/                  # Generated synthetic sample images
├── src/docscanner/
│   ├── pipeline.py           # Multi-cue detector, quad scoring, homography, Sauvola/color enhancement, PDF export
│   ├── camera.py             # Stream loader, EMA corner stability + sharpness gate, technical HUD
│   ├── samples.py            # 8 deterministic ground-truth synthetic test scenes
│   └── benchmark.py          # IoU / corner-error evaluation runner and figure generator
└── tests/
    ├── test_pipeline.py      # Geometry, multi-cue, Sauvola, PDF, benchmark, and CLI tests
    ├── test_camera.py        # Stream parsing, focus-gated lock, and HUD tests
    └── run_browser_check.py  # Headless Playwright verification of the Streamlit workbench
```

## Setup & Usage

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. Streamlit Workbench

```powershell
streamlit run app.py
```

Exposes all 8 built-in scenes, file uploads, live IP/webcam capture, manual Canny vs. auto multi-cue switching, normalized manual corner overrides (`TL/TR/BR/BL`), aspect ratio locking (`auto`, `A4`, `Letter`, `Receipt`), a live multi-page PDF queue, exact 3×3 homography `H` and $\kappa(H)$ diagnostics, side-by-side enhancement comparisons, and the live benchmark table.

### 2. Command-Line Interface

```powershell
# Generate synthetic samples in samples/
python cli.py --init-samples

# Scan a single image and save intermediate stages + telemetry JSON
python cli.py samples/sample_shadow.png -o output/shadow_scan.png --mode sauvola --save-steps --json-metrics output/metrics.json

# Batch-scan a folder into a single multi-page PDF
python cli.py samples/ -o output/batch/ --mode color --pdf output/scanned_bundle.pdf

# Run the 8-scene benchmark and regenerate the pipeline figure
python cli.py --benchmark --benchmark-out output/benchmark_summary.json
python cli.py --figure assets/demo_pipeline.png
```

### 3. Native Live Scanner (Phone IP Stream or Webcam)

```powershell
python live.py --source http://192.168.0.100:8080/video --auto-capture --min-sharpness 40
# Or local / virtual webcam index:
python live.py --source 0
```

Controls: `[Space]` manual PNG capture, `[P]` export captured session pages to PDF, `[M]` cycle enhancement mode, `[A]` toggle auto-capture, `[Q]`/`[Esc]` quit.

### 4. Verification

```powershell
pip install -r requirements-dev.txt
playwright install chromium
pytest -v
python tests/run_browser_check.py
```

## Known Limits & Failure Modes

- **Near-zero paper/background contrast (`white_on_white_stress`):** When white paper sits on a white surface under diffused lighting, outer page edges drop below the contrast of printed internal frames or tables. As documented in the benchmark table (`IoU = 0.1580`), the auto detector can lock onto an internal figure box instead of the page boundary; use the sidebar's **Manual Corner Override** in such cases.
- **Non-planar pages:** A 3×3 projective homography assumes a flat sheet. Strongly curled book spines, crumpled receipts, or folded pages require mesh/TPS dewarping beyond a planar homography.
- **Specular glare and heavy corner occlusion:** Bright flash glare across a corner or fingers covering two adjacent corners can break polygon convexity even with convex-hull recovery.
- **Synthetic vs. real-world benchmark scope:** The 8-scene benchmark provides exact pixel-level ground truth for regression testing and ablation, not a replacement for real smartphone camera variance (lens distortion, rolling shutter, motion blur).
