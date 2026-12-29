# BORDER-X

AI-Based Intelligent Video Analytics Platform for Existing CCTV Infrastructure.

## Phase 1 & Phase 2 Capabilities

- **Phase 1**: OpenCV `VideoCapture` / `VideoWriter` pipeline that reads recorded video sequentially, overlays frame numbers, preserves dimensions and approximate FPS, and exports MP4 output.
- **Phase 2**: Optional Ultralytics YOLO person detection (COCO class ID `0`, `"person"`) using `yolo11n.pt` on CPU by default.
- **Phase 3**: Optional ByteTrack person tracking (`--track`) with configurable polygon restricted-zone entry (`ZONE_ENTRY`) and directed line-crossing (`LINE_CROSSING`) event detection, plus optional JSON event export (`--events-out`).
- **Phase 4**: Optional deterministic, explainable incident scoring and deduplication (`--incidents`, `--rules`, `--incidents-out`).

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

### Phase 3 (ByteTrack Person Tracking & Zone/Line Events)

```powershell
.\.venv\Scripts\python.exe -m border_x.cli path\to\input.mp4 --output-dir output --track --config config.json --events-out output\events.json
```

Example `config.json` (pixel coordinates):

```json
{
  "zones": [
    {
      "id": "restricted_a",
      "vertices": [[100, 100], [300, 100], [300, 240], [100, 240]]
    }
  ],
  "lines": [
    {
      "id": "gate_1",
      "start": [200, 50],
      "end": [200, 240],
      "tolerance": 5.0
    }
  ]
}
```

**Tracking & Event Notes / Limitations**:
- **Track IDs**: ByteTrack IDs are local to a single video-processing job (reset automatically between jobs) and are **not** real-world identities; IDs may reset after occlusion or re-entry.
- **Zone Entry (`ZONE_ENTRY`)**: Uses the bounding-box bottom-center point. Emits once on transition from outside to inside (including if a track is first observed inside the zone), deduplicates while staying inside, and re-emits on re-entry after exit.
- **Line Crossing (`LINE_CROSSING`)**: Uses a per-track, per-line state machine over consecutive bottom-center positions. A crossing is confirmed only when the track traverses the **interior** of the finite segment (or touches the interior and emerges on the opposite side) and reaches the opposite stable side outside `tolerance` (pixels) with matching direction. Endpoint touches, endpoint bypasses, and jitter within `tolerance` do not trigger crossings.
- **Observation Gap**: If a track is missing for more than `max_observation_gap_frames` (default `30` frames), its line-crossing history is reset so crossings are not inferred across long occlusions.
- **Events & Export**: All events are observations (not verified threats) and are kept in memory / optionally exported atomically to JSON (`--events-out` is validated against source, output, and config paths).

### Phase 4 (Explainable Risk Scoring & Incident Records)

```powershell
.\.venv\Scripts\python.exe -m border_x.cli path\to\input.mp4 --output-dir output --track --config config.json --incidents-out output\incidents.json
```

**Scoring & Severity Bands** (prototype operational priority categories, not probabilities or validated threat assessments):
- Default base scores: `ZONE_ENTRY = 60`, `LINE_CROSSING = 45` (configurable via `--rules rules.json` with optional `geometry_adjustments`, clamped to `0–100`).
- Severity bands: `LOW` (`0–24`), `MEDIUM` (`25–49`), `HIGH` (`50–74`), `CRITICAL` (`75–100`).
- **Deduplication**: Uses an inclusive sliding inactivity window (`dedup_window_seconds`, default `10.0s`) with exact decimal timestamp comparison. Equivalent events sharing `(source_video, job_id, track_id, event_type, geometry_id, direction)` within the window merge into one incident, updating `latest_frame`, `latest_timestamp_seconds`, `observation_count`, and bounded `evidence_refs`.
- **Track IDs**: `track_id` remains a temporary tracker-local identifier, not a real-world identity.

#### Incident report safety

Choose a fresh path for each CLI run. `--incidents-out` refuses an existing destination
before video processing. The exporter also enforces exclusive creation at publication
time, so two jobs racing for the same path cannot both publish.

For a single Python export, use `IncidentExportContext(source_video=source)` and
pass any other job files that need protection. To refresh a report during one job,
create an overwrite-enabled context **before the first export** and reuse that same
object. Supply the actual source, processed video, and report target. Explicitly pass
each optional job path or `None` if that resource is absent. Use `extra_protected`
for additional files.

```python
from border_x.incidents import IncidentExportContext, export_incidents_json

report = "output/incident-review.json"
context = IncidentExportContext(
    source_video="input.mp4",
    processed_video="output/input_processed.mp4",
    analytics_config="config.json",
    rules_config=None,
    events_json=None,
    allow_overwrite=True,
    authorized_target=report,
)
export_incidents_json([], report, context)  # exclusive first publication
export_incidents_json(result.incidents, report, context)  # same job and context
```

A pathname alone cannot authorize replacement. A fresh context cannot take over an
existing report, even after a process restart. Refresh checks the previous publication's
file identity, size and modification time. Use one writer per refresh context and a
trusted output directory. The check and replacement are separate filesystem operations,
so do not allow external edits during refresh.

The exporter closes a temporary sibling before publishing. First publication uses
a non-replacing rename on Windows and a hard link on POSIX (requires hard-link support).
Authorized refresh uses atomic replacement. A write failure leaves the previous report
intact or the new destination absent. On failure, retry with the same context after
resolving the underlying I/O error.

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
