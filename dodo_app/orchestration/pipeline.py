from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2

from ..analytics.analytics import (
    AnalyticsSummary,
    build_events_dataframe,
    calculate_analytics_summary,
    save_report_json,
)
from ..core.config import AppConfig, TableRoi
from ..core.errors import VideoReadError
from ..ingestion.roi import resolve_table_zones
from ..ingestion.video import (
    VideoMetadata,
    create_video_writer,
    open_video_capture,
    read_video_metadata,
)
from ..state.events import TableEvent
from ..utils.logger_helper import (
    log_analytics_summary,
    log_processing_finished,
    log_processing_progress,
    log_processing_started,
    log_table_zones,
)
from .processor import FrameContext, FrameProcessor


@dataclass
class VideoPipeline:
    frame_processor_factory: Callable[[tuple[TableRoi, ...], VideoMetadata], FrameProcessor]

    def run(self, config: AppConfig) -> VideoMetadata:
        capture = open_video_capture(str(config.video_path))
        metadata = read_video_metadata(capture)
        ok, first_frame = capture.read()
        if not ok:
            capture.release()
            raise VideoReadError.for_first_frame(str(config.video_path))

        table_zones = resolve_table_zones(first_frame, config)
        log_table_zones(table_zones)
        frame_processor = self.frame_processor_factory(table_zones, metadata)
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        writer = create_video_writer(str(config.output_path), metadata)
        started_at = time.perf_counter()
        events: list[TableEvent] = []

        log_processing_started(config, metadata)
        next_progress_threshold = config.log_every_percent

        try:
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                context = FrameContext(
                    frame_index=frame_index,
                    timestamp_sec=frame_index / metadata.fps,
                )
                processing_result = frame_processor.process(frame, context)
                writer.write(processing_result.frame)
                events.extend(processing_result.events)
                frame_index += 1

                if metadata.frame_count > 0:
                    progress = int((frame_index / metadata.frame_count) * 100)
                    if progress >= next_progress_threshold:
                        log_processing_progress(
                            progress,
                            frame_index,
                            metadata.frame_count,
                        )
                        while next_progress_threshold <= progress:
                            next_progress_threshold += config.log_every_percent
        finally:
            capture.release()
            writer.release()

        elapsed_sec = time.perf_counter() - started_at
        log_processing_finished(
            frame_index,
            elapsed_sec,
            config.output_path,
        )
        analytics_summary = self._build_analytics_summary(events)
        report_path = self._build_report_path(config)
        save_report_json(report_path, analytics_summary, events)
        log_analytics_summary(analytics_summary)
        return metadata

    def _build_analytics_summary(
        self,
        events: list[TableEvent],
    ) -> AnalyticsSummary:
        events_df = build_events_dataframe(events)
        return calculate_analytics_summary(events_df)

    def _build_report_path(self, config: AppConfig) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"report_{config.video_path.stem}_{timestamp}.json"
        return config.report_dir / report_name
