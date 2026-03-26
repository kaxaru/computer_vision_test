from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TableRoi:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class AppConfig:
    video_path: Path
    output_path: Path
    report_dir: Path = Path("report")
    log_every_percent: int = 5
    table_zones: tuple[TableRoi, ...] | None = None
    select_roi: bool = False
    detector_model: str = "yolov8n.pt"
    detector_tracker: str = "botsort.yaml"
    person_confidence: float = 0.25
    detector_dedup_iou_threshold: float = 0.7
    detector_dedup_center_distance_ratio: float = 0.25
    detector_track_smoothing_window: int = 5
    detector_frame_step: int = 1
    detector_inference_max_width: int = 1280
    occupancy_anchor_vertical_offset_ratio: float = 0.15
    occupancy_anchor_horizontal_offset_ratio: float = 0.15
    state_confirmation_seconds: float = 5.0
