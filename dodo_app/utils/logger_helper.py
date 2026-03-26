from __future__ import annotations

import json
from pathlib import Path

from ..analytics.analytics import AnalyticsSummary
from ..core.config import AppConfig, TableRoi
from ..core.logger import logger
from ..ingestion.video import VideoMetadata


def log_processing_started(config: AppConfig, metadata: VideoMetadata) -> None:
    logger.info(
        "Processing started: input={} output={} fps={:.2f} size={}x{} frames={}",
        config.video_path,
        config.output_path,
        metadata.fps,
        metadata.width,
        metadata.height,
        metadata.frame_count,
    )

def log_processing_progress(
    progress: int, frame_index: int, total_frames: int
) -> None:
    logger.info(
        "Processing progress: {}% ({}/{} frames)",
        progress,
        frame_index,
        total_frames,
    )

def log_processing_finished(
    frame_index: int, elapsed_sec: float, output_path: Path
) -> None:
    logger.info(
        "Processing finished: frames={} elapsed={:.2f}s output={}",
        frame_index,
        elapsed_sec,
        output_path,
    )

def log_analytics_summary(summary: AnalyticsSummary) -> None:
    average_delay = (
        f"{summary.average_delay_sec:.2f}s"
        if summary.average_delay_sec is not None
        else "n/a"
    )
    logger.info(
        "Analytics summary: events={} valid_intervals={} average_delay={}",
        summary.events_count,
        summary.valid_intervals_count,
        average_delay,
    )


def log_table_zones(table_zones: tuple[TableRoi, ...]) -> None:
    serialized_zones = json.dumps(
        [
            [zone.x, zone.y, zone.width, zone.height]
            for zone in table_zones
        ],
        ensure_ascii=False,
    )
    logger.info("Resolved table zones: {}", serialized_zones)
