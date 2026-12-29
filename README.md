# BORDER-X

AI-Based Intelligent Video Analytics Platform for Existing CCTV Infrastructure.

## Phase 1 & Phase 2 Capabilities

- **Phase 1**: OpenCV `VideoCapture` / `VideoWriter` pipeline that reads recorded video sequentially, overlays frame numbers, preserves dimensions and approximate FPS, and exports MP4 output.
- **Phase 2**: Optional Ultralytics YOLO person detection (COCO class ID `0`, `"person"`) using `yolo11n.pt` on CPU by default.

## Tested Environment

- Python `3.14.2`
- `opencv-python` (`cv2` `5.1.0`)
- `numpy` `2.5.5`
- `ultralytics` `8.4.265`
- `pytest` `9.2.0`

## Setup

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

### Phase 1 (Frame-number overlay only)

```powershell
.\.venv\Scripts\python.exe -m border_x.cli path\to\input.mp4 --output-dir output
```

### Phase 2 (CPU YOLO person detection)

```powershell
.\.venv\Scripts\python.exe -m border_x.cli path\to\input.mp4 --output-dir output --detect
```

Optional detection flags:
- `--model`: YOLO model name or weights path (default: `yolo11n.pt`)
- `--confidence`: Confidence threshold in `(0.0, 1.0]` (default: `0.25`)
- `--imgsz`: Inference image size (default: `640`)
- `--device`: Inference device, e.g. `cpu` or `0` (default: `cpu`)

Processed videos are saved to `<output-dir>/<input_stem>_processed.mp4` (default `output/`). The CLI reports frame-level **Person observations** (total detections summed across frames, not unique tracked people) and **Processing FPS** (frames per second achieved during processing).

## Model Weights & Caching

When `--detect` is used with a pretrained model name such as `yolo11n.pt`, Ultralytics automatically downloads the weights on first use (if not already present) and caches them locally in the Ultralytics cache/current working directory. Downloaded `.pt` weights, generated videos, and temporary files are excluded from Git via `.gitignore`.

## Testing

Run the automated test suite (uses mocked YOLO outputs so no weight download is required):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run the optional manual smoke test with real pretrained `yolo11n.pt` weights:

```powershell
$env:BORDER_X_RUN_SMOKE_TEST="1"; .\.venv\Scripts\python.exe -m pytest -v tests/test_detection.py -k test_manual_yolo_smoke
```
