# Perspective Document & Receipt Scanner (Classical CV)

A beginner-friendly, portfolio-ready **Computer Vision** project built entirely with **classical CV techniques** (no deep learning or GPU required). Upload an angled photo of a receipt, page, or whiteboard—or test with the built-in synthetic samples—and watch each stage of the pipeline flatten and enhance it into a clean scan.

![Pipeline Demo: Detected Corners, Canny Edges, and Scanned Output](assets/demo_pipeline.png)

---

## How the Classical CV Pipeline Works

1. **Resize & Grayscale** — Downscales the image for fast, scale-consistent edge detection while preserving the scale ratio so the final warp runs at full resolution.
2. **Gaussian Blur** — Smooths high-frequency noise (`cv2.GaussianBlur`) so paper textures don't create false edges.
3. **Canny Edge Detection + Morphological Closing** — Extracts strong gradients (`cv2.Canny`) and bridges tiny gaps along paper borders (`cv2.morphologyEx` with `MORPH_CLOSE`).
4. **Contour Extraction & Polygon Approximation** — Ranks the largest contours by area and simplifies them with Ramer–Douglas–Peucker (`cv2.approxPolyDP`) until a convex 4-corner quadrilateral is found.
5. **Corner Ordering & 4-Point Perspective Transform** — Orders corners canonically as `[TL, TR, BR, BL]` via coordinate sum/difference geometry, computes a homography (`cv2.getPerspectiveTransform`), and warps (`cv2.warpPerspective`) the tilted quad into a flat top-down rectangle.
6. **Scan Enhancement** — Choose between:
   - `bw`: Gaussian Adaptive Thresholding (classic crisp scanner look)
   - `gray`: CLAHE local contrast enhancement
   - `color`: Morphological background estimation & illumination normalization (removes shadows while keeping colored ink)
   - `original`: Raw perspective-corrected crop

---

## Project Structure

```text
Document_Scanner/
├── app.py                  # Interactive Streamlit web UI (samples, upload, live camera)
├── cli.py                  # Command-line scanner + sample generator
├── live.py                 # High-FPS native OpenCV live scanner window
├── requirements.txt        # Runtime dependencies
├── requirements-dev.txt    # Dev/test dependencies (pytest, playwright)
├── src/
│   └── docscanner/
│       ├── __init__.py
│       ├── camera.py       # Camera stream loader, stability tracker, and HUD overlay
│       ├── pipeline.py     # Core OpenCV + NumPy scanning pipeline
│       └── samples.py      # Synthetic tilted receipt & notes generators
├── tests/
│   ├── run_browser_check.py
│   ├── test_camera.py      # Unit tests for camera source parsing & stability tracker
│   └── test_pipeline.py    # Unit & end-to-end geometry tests
└── samples/                # Optional generated sample images
```

---

## Quick Start

### 1. Create a virtual environment & install dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Interactive Web App

```bash
streamlit run app.py
```

Inside the app you can:
- Test immediately with built-in tilted samples, upload your own photo, or connect a **Live Phone / Webcam Stream** (`http://<phone-ip>:8080/video` or webcam index `0`) with steady-frame auto-capture
- Tune **Canny thresholds**, **Gaussian blur**, and **Adaptive threshold** parameters live
- Inspect every intermediate CV stage (**Grayscale → Edges → Warped → Corner Coordinates**)
- Download the scanned result as a PNG

### 3. Use the Native Live Scanner (High-FPS OpenCV Window)

Connect a phone IP stream (e.g., Android **IP Webcam**) or a virtual/USB webcam (`0`, `1`):

```bash
python live.py --source http://192.168.0.100:8080/video --auto-capture
# Or with a local/virtual webcam:
python live.py --source 0
```

Controls: `[Space]` manual save, `[A]` toggle auto-capture, `[Q]`/`[Esc]` quit.

### 4. Use the CLI

Generate sample images in `samples/` and scan one while saving intermediate CV stages:

```bash
python cli.py --init-samples
python cli.py samples/sample_receipt.png -o output/receipt_scan.png --mode bw --save-steps
```

### 4. Run Tests

```bash
pip install -r requirements-dev.txt
pytest
```

---

## Next Steps to Level Up This Repo
Once you're comfortable with this classical pipeline, great v2 extensions include:
- **Interactive manual corner dragging** in the UI for low-contrast photos
- **Multi-page PDF export** (`img2pdf` or `Pillow`)
- **OCR text extraction** (`Tesseract` or `EasyOCR`) to parse receipt totals into JSON
