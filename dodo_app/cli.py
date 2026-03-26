from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .core.config import AppConfig, TableRoi
from .core.settings import (
    get_float_setting,
    get_int_setting,
    get_str_setting,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_table_zones_data(value: object) -> tuple[TableRoi, ...]:
    if not isinstance(value, list):
        raise ValueError("Table zones config must be a JSON array")
    table_zones: list[TableRoi] = []
    for zone in value:
        if not isinstance(zone, list | tuple) or len(zone) != 4:
            raise ValueError(
                "Each table zone entry must contain [x, y, width, height]"
            )
        x, y, width, height = zone
        if not all(isinstance(item, int) for item in (x, y, width, height)):
            raise ValueError(
                "Each table zone entry must contain integer coordinates"
            )
        table_zones.append(
            TableRoi(
                x=x,
                y=y,
                width=width,
                height=height,
            )
        )
    return tuple(table_zones)


def _load_table_zones_from_file(path_value: str | None) -> tuple[TableRoi, ...] | None:
    if path_value is None or not path_value.strip():
        return None
    config_path = Path(path_value).expanduser()
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    try:
        parsed_value = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Table zones config file not found: {config_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Table zones config file must contain a valid JSON array: {config_path}"
        ) from error
    return _parse_table_zones_data(parsed_value)


def parse_args(argv: Sequence[str] | None = None) -> AppConfig:
    parser = argparse.ArgumentParser(
        prog="dodo",
        description="Table cleanup detection",
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to the input video file",
    )
    parser.add_argument(
        "--output",
        default="output.mp4",
        help="Path to the output video file",
    )
    parser.add_argument(
        "--log-every-percent",
        type=int,
        default=5,
        help="Log processing progress every N percent",
    )
    parser.add_argument(
        "--select-roi",
        action="store_true",
        help="Select table ROI interactively from the first frame",
    )
    parser.add_argument(
        "--roi",
        nargs=4,
        action="append",
        type=int,
        metavar=("X", "Y", "W", "H"),
        help="Table ROI coordinates. May be passed multiple times",
    )
    args = parser.parse_args(argv)
    table_zones = (
        tuple(
            TableRoi(
                x=zone[0],
                y=zone[1],
                width=zone[2],
                height=zone[3],
            )
            for zone in args.roi
        )
        if args.roi is not None
        else None
    )
    if table_zones is None:
        table_zones = _load_table_zones_from_file(
            get_str_setting("TABLE_ZONES_PATH", "")
        )
    return AppConfig(
        video_path=Path(args.video).expanduser().resolve(),
        output_path=Path(args.output).expanduser().resolve(),
        report_dir=(Path(__file__).resolve().parents[1] / "report").resolve(),
        log_every_percent=max(1, min(100, args.log_every_percent)),
        table_zones=table_zones,
        select_roi=bool(args.select_roi),
        detector_model=get_str_setting("DETECTOR_MODEL", "yolov8n.pt"),
        detector_tracker=get_str_setting("DETECTOR_TRACKER", "botsort.yaml"),
        person_confidence=max(0.0, min(1.0, get_float_setting("PERSON_CONFIDENCE", 0.25))),
        detector_dedup_iou_threshold=max(
            0.0,
            min(1.0, get_float_setting("DETECTOR_DEDUP_IOU_THRESHOLD", 0.7)),
        ),
        detector_dedup_center_distance_ratio=max(
            0.0,
            get_float_setting("DETECTOR_DEDUP_CENTER_DISTANCE_RATIO", 0.25),
        ),
        detector_track_smoothing_window=max(
            1,
            get_int_setting("DETECTOR_TRACK_SMOOTHING_WINDOW", 5),
        ),
        detector_frame_step=max(
            1,
            get_int_setting("DETECTOR_FRAME_STEP", 1),
        ),
        detector_inference_max_width=max(
            0,
            get_int_setting("DETECTOR_INFERENCE_MAX_WIDTH", 1280),
        ),
        occupancy_anchor_vertical_offset_ratio=max(
            0.0,
            min(1.0, get_float_setting("OCCUPANCY_ANCHOR_VERTICAL_OFFSET_RATIO", 0.15)),
        ),
        occupancy_anchor_horizontal_offset_ratio=max(
            0.0,
            min(1.0, get_float_setting("OCCUPANCY_ANCHOR_HORIZONTAL_OFFSET_RATIO", 0.15)),
        ),
        state_confirmation_seconds=max(
            1.0,
            get_float_setting("STATE_CONFIRMATION_SECONDS", 5.0),
        ),
    )
