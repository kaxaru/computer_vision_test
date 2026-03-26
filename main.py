from dodo_app.cli import parse_args
from dodo_app.core.logger import configure_logging
from dodo_app.inference.detection import YoloPersonDetector
from dodo_app.orchestration.pipeline import VideoPipeline
from dodo_app.orchestration.processor import TableOccupancyFrameProcessor
from dodo_app.state.occupancy import (
    ThreePointOccupancyEstimator,
    resolve_confirmation_frames,
)


def main() -> None:
    configure_logging()
    config = parse_args()
    detector = YoloPersonDetector(
        model_path=config.detector_model,
        tracker_config=config.detector_tracker,
        confidence_threshold=config.person_confidence,
        dedup_iou_threshold=config.detector_dedup_iou_threshold,
        dedup_center_distance_ratio=config.detector_dedup_center_distance_ratio,
        track_smoothing_window=config.detector_track_smoothing_window,
        frame_step=config.detector_frame_step,
        inference_max_width=config.detector_inference_max_width,
    )
    pipeline = VideoPipeline(
        frame_processor_factory=lambda table_zones, metadata: TableOccupancyFrameProcessor(
            table_zones=table_zones,
            person_detector=detector,
            transition_highlight_frames=max(1, round(metadata.fps)),
            anchor_vertical_offset_ratio=config.occupancy_anchor_vertical_offset_ratio,
            anchor_horizontal_offset_ratio=config.occupancy_anchor_horizontal_offset_ratio,
            occupancy_estimator=ThreePointOccupancyEstimator(
                table_zones=table_zones,
                confirmation_frames=resolve_confirmation_frames(
                    confirmation_seconds=config.state_confirmation_seconds,
                    fps=metadata.fps,
                ),
                anchor_vertical_offset_ratio=config.occupancy_anchor_vertical_offset_ratio,
                anchor_horizontal_offset_ratio=config.occupancy_anchor_horizontal_offset_ratio,
            ),
        )
    )
    pipeline.run(config)


if __name__ == "__main__":
    main()
