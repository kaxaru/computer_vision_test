# Dodo

## Setup

1. Install `uv`:

```bash
pip install uv
```

2. Install project dependencies:

```bash
uv sync
```

## Run

Basic example:

```bash
uv run python main.py --video "data/видео 1.mp4" --output "out/video1.mp4"
```

## Test Scenario

Main test video:

```text
data/видео 1.mp4
```

Selected table:
- large table in front of the camera

Alternative test coordinates are available in:

```text
config_table_zones.example.json
```

Current measured result for the main video:
- report: `report/report_видео 1_20260326_022729.json`
- `average_delay_sec = 14.59`
- `valid_intervals_count = 10`

## ROI Selection

### Interactive selection

Use `--select-roi` if you want to mark table zones manually on the first frame:

```bash
uv run python main.py --video "data/видео 1.mp4" --output "out/video1.mp4" --select-roi
```

You can select several zones for one table.
After each selection the app asks for the next zone.
Press `Esc` or finish with an empty selection to stop.

### Manual CLI zones

You can pass several `--roi` arguments:

```bash
uv run python main.py --video "data/видео 1.mp4" --output "out/video1.mp4" --roi 100 120 260 180 --roi 420 140 240 180
```

Each `--roi` is interpreted as:

```text
X Y WIDTH HEIGHT
```

### Zones from `.env`

If you do not pass `--roi` and do not use `--select-roi`, the app tries to load table zones from `.env`.

Example:

```env
TABLE_ZONES_PATH=config_table_zones.json
```

If you want to use the example coordinates from the repository:

```env
TABLE_ZONES_PATH=config_table_zones.example.json
```

The JSON file must contain an array of zones:

```json
[
  [100, 120, 260, 180],
  [420, 140, 240, 180]
]
```

## Event Detection Logic

The current event logic is:
- YOLO detects people and assigns `track_id`
- person bbox is smoothed over the last `N` frames for the same track
- a person is matched to the selected table if at least `2 of 3` anchor points fall inside one table zone
- `raw_state` is `OCCUPIED` if at least one matched person exists, otherwise `EMPTY`
- confirmed state changes only after `STATE_CONFIRMATION_SECONDS`

Events are emitted only on confirmed transitions:
- `EMPTY -> OCCUPIED` produces:
  - `approach_to_table`
  - `table_occupied`
- `OCCUPIED -> EMPTY` produces:
  - `table_empty`

Analytics for delay is calculated as:
- for each `table_empty`, find the next `approach_to_table`
- compute `approach_to_table.timestamp_sec - table_empty.timestamp_sec`
- calculate the average over all valid intervals

## Additional Settings

Additional technical settings are stored in `.env`.

Current example:

```env
# YOLO settings
DETECTOR_MODEL=yolov8n.pt
DETECTOR_TRACKER=botsort.yaml
PERSON_CONFIDENCE=0.15
DETECTOR_DEDUP_IOU_THRESHOLD=0.7
DETECTOR_DEDUP_CENTER_DISTANCE_RATIO=0.25
DETECTOR_TRACK_SMOOTHING_WINDOW=5
DETECTOR_FRAME_STEP=1
DETECTOR_INFERENCE_MAX_WIDTH=1280

# Occupancy smoothing
STATE_CONFIRMATION_SECONDS=3
OCCUPANCY_ANCHOR_VERTICAL_OFFSET_RATIO=0.15
OCCUPANCY_ANCHOR_HORIZONTAL_OFFSET_RATIO=0.15

# Table zones config
TABLE_ZONES_PATH=config_table_zones.json

# ROI preview window size
ROI_PREVIEW_MAX_WIDTH=1600
ROI_PREVIEW_MAX_HEIGHT=900
```

## Output

Processed video is written to the path passed in `--output`.

Analytics report is saved to:

```text
report/report_{video_name}_{timestamp}.json
```

The report contains:
- `summary`
- `events`

`summary` includes:
- `events_count`
- `valid_intervals_count`
- `average_delay_sec`
- `occupied_intervals_count`
- `average_occupied_duration_sec`

Each event includes:
- `event_type`
- `timestamp_sec`
- `frame_index`
- `state`

## Tracking

Person detection uses Ultralytics tracking mode, so each detected person may get a stable `track_id` on the output video.

Tracker type is configured in `.env`:

```env
DETECTOR_TRACKER=botsort.yaml
```

You can switch to:

```env
DETECTOR_TRACKER=bytetrack.yaml
```

If the detector draws duplicate boxes for one person, you can tune post-filtering in `.env`:

```env
DETECTOR_DEDUP_IOU_THRESHOLD=0.7
DETECTOR_DEDUP_CENTER_DISTANCE_RATIO=0.25
```

Tracked people can also be smoothed over the last `N` frames:

```env
DETECTOR_TRACK_SMOOTHING_WINDOW=5
```

For faster processing on CPU you can reduce inference work:

```env
DETECTOR_FRAME_STEP=2
DETECTOR_INFERENCE_MAX_WIDTH=1280
```

`DETECTOR_FRAME_STEP=2` runs detection every second frame and reuses the last detections in between. `DETECTOR_INFERENCE_MAX_WIDTH` rescales the frame before YOLO inference and then restores bbox coordinates back to the original frame.

Occupancy matching uses 3 anchor points on one horizontal line slightly above the lower edge of the person bbox. A person is matched to a table zone if at least 2 of 3 points fall inside the same zone.
