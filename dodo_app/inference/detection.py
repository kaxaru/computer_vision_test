from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Protocol

import cv2
from numpy.typing import NDArray

from ..core.logger import logger


@dataclass(frozen=True)
class DetectedPerson:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    track_id: int | None = None

    @property
    def bottom_center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, self.y2)


class PersonDetector(Protocol):
    def detect(self, frame: NDArray) -> list[DetectedPerson]: ...


@dataclass
class YoloPersonDetector:
    model_path: str
    tracker_config: str = "botsort.yaml"
    confidence_threshold: float = 0.25
    dedup_iou_threshold: float = 0.7
    dedup_center_distance_ratio: float = 0.25
    track_smoothing_window: int = 5
    frame_step: int = 1
    inference_max_width: int = 1280
    _model: Any = field(init=False, repr=False)
    _frame_index: int = field(default=0, init=False, repr=False)
    _track_history: dict[int, deque[tuple[int, int, int, int]]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _track_last_seen: dict[int, int] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _cached_detections: list[DetectedPerson] = field(
        default_factory=list,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        logger.info(
            "Start init model {} with tracker {}",
            self.model_path,
            self.tracker_config,
        )
        config_dir = Path(__file__).resolve().parents[2] / ".yolo_config"
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
        from ultralytics import YOLO

        self._model = YOLO(self.model_path)
        logger.info("Model YOLO loaded.")

    def detect(self, frame: NDArray) -> list[DetectedPerson]:
        self._frame_index += 1
        if (
            self.frame_step > 1
            and self._cached_detections
            and self._frame_index % self.frame_step != 1
        ):
            return list(self._cached_detections)

        inference_frame, scale_ratio = self._prepare_inference_frame(frame)
        detections: list[DetectedPerson] = []
        results = self._model.track(
            source=inference_frame,
            conf=self.confidence_threshold,
            classes=[0],
            verbose=False,
            persist=True,
            tracker=self.tracker_config,
        )
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            coordinates = boxes.xyxy.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            track_ids = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else [None] * len(coordinates)
            )
            for xyxy, confidence, track_id in zip(
                coordinates,
                confidences,
                track_ids,
                strict=True,
            ):
                x1, y1, x2, y2 = self._restore_box_coordinates(
                    xyxy=xyxy,
                    scale_ratio=scale_ratio,
                    frame_width=frame.shape[1],
                    frame_height=frame.shape[0],
                )
                detections.append(
                    DetectedPerson(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=confidence,
                        track_id=track_id,
                    )
                )
        deduplicated_detections = self._deduplicate_detections(detections)
        smoothed_detections = self._smooth_tracked_detections(deduplicated_detections)
        self._cached_detections = list(smoothed_detections)
        return smoothed_detections

    def _deduplicate_detections(
        self,
        detections: list[DetectedPerson],
    ) -> list[DetectedPerson]:
        unique_detections: list[DetectedPerson] = []
        for detection in sorted(
            detections,
            key=lambda item: item.confidence,
            reverse=True,
        ):
            if any(
                self._is_duplicate_detection(detection, candidate)
                for candidate in unique_detections
            ):
                continue
            unique_detections.append(detection)
        return unique_detections

    def _is_duplicate_detection(
        self,
        left: DetectedPerson,
        right: DetectedPerson,
    ) -> bool:
        if self._calculate_iou(left, right) < self.dedup_iou_threshold:
            return False
        left_center = self._get_box_center(left)
        right_center = self._get_box_center(right)
        center_distance = math.dist(left_center, right_center)
        reference_size = min(
            self._get_box_diagonal(left),
            self._get_box_diagonal(right),
        )
        return (
            center_distance
            <= reference_size * self.dedup_center_distance_ratio
        )

    def _calculate_iou(
        self,
        left: DetectedPerson,
        right: DetectedPerson,
    ) -> float:
        intersection_x1 = max(left.x1, right.x1)
        intersection_y1 = max(left.y1, right.y1)
        intersection_x2 = min(left.x2, right.x2)
        intersection_y2 = min(left.y2, right.y2)
        intersection_width = max(0, intersection_x2 - intersection_x1)
        intersection_height = max(0, intersection_y2 - intersection_y1)
        intersection_area = intersection_width * intersection_height
        if intersection_area == 0:
            return 0.0
        left_area = (left.x2 - left.x1) * (left.y2 - left.y1)
        right_area = (right.x2 - right.x1) * (right.y2 - right.y1)
        union_area = left_area + right_area - intersection_area
        if union_area <= 0:
            return 0.0
        return intersection_area / union_area

    def _get_box_center(
        self,
        detection: DetectedPerson,
    ) -> tuple[float, float]:
        return (
            (detection.x1 + detection.x2) / 2,
            (detection.y1 + detection.y2) / 2,
        )

    def _get_box_diagonal(self, detection: DetectedPerson) -> float:
        width = detection.x2 - detection.x1
        height = detection.y2 - detection.y1
        return max(1.0, math.hypot(width, height))

    def _smooth_tracked_detections(
        self,
        detections: list[DetectedPerson],
    ) -> list[DetectedPerson]:
        if self.track_smoothing_window <= 1:
            self._cleanup_stale_tracks()
            return detections
        smoothed_detections: list[DetectedPerson] = []
        for detection in detections:
            if detection.track_id is None:
                smoothed_detections.append(detection)
                continue
            history = self._track_history.setdefault(
                detection.track_id,
                deque(maxlen=self.track_smoothing_window),
            )
            history.append((detection.x1, detection.y1, detection.x2, detection.y2))
            self._track_last_seen[detection.track_id] = self._frame_index
            smoothed_detections.append(
                DetectedPerson(
                    x1=self._median_coordinate(history, 0),
                    y1=self._median_coordinate(history, 1),
                    x2=self._median_coordinate(history, 2),
                    y2=self._median_coordinate(history, 3),
                    confidence=detection.confidence,
                    track_id=detection.track_id,
                )
            )
        self._cleanup_stale_tracks()
        return smoothed_detections

    def _median_coordinate(
        self,
        history: deque[tuple[int, int, int, int]],
        index: int,
    ) -> int:
        return int(round(median(box[index] for box in history)))

    def _cleanup_stale_tracks(self) -> None:
        stale_after_frames = max(15, self.track_smoothing_window * 3)
        stale_track_ids = [
            track_id
            for track_id, last_seen_frame in self._track_last_seen.items()
            if self._frame_index - last_seen_frame > stale_after_frames
        ]
        for track_id in stale_track_ids:
            self._track_last_seen.pop(track_id, None)
            self._track_history.pop(track_id, None)

    def _prepare_inference_frame(
        self,
        frame: NDArray,
    ) -> tuple[NDArray, float]:
        if self.inference_max_width <= 0 or frame.shape[1] <= self.inference_max_width:
            return frame, 1.0
        scale_ratio = self.inference_max_width / frame.shape[1]
        resized_width = int(round(frame.shape[1] * scale_ratio))
        resized_height = int(round(frame.shape[0] * scale_ratio))
        resized_frame = cv2.resize(
            frame,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA,
        )
        return resized_frame, scale_ratio

    def _restore_box_coordinates(
        self,
        xyxy: list[float],
        scale_ratio: float,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, int, int]:
        if scale_ratio == 1.0:
            x1, y1, x2, y2 = [int(value) for value in xyxy]
        else:
            x1, y1, x2, y2 = [
                int(round(value / scale_ratio))
                for value in xyxy
            ]
        x1 = min(max(x1, 0), frame_width)
        y1 = min(max(y1, 0), frame_height)
        x2 = min(max(x2, 0), frame_width)
        y2 = min(max(y2, 0), frame_height)
        return x1, y1, x2, y2
