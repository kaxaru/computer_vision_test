from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from ..core.config import TableRoi
from ..inference.detection import DetectedPerson


class TableState(StrEnum):
    EMPTY = "EMPTY"
    OCCUPIED = "OCCUPIED"

@dataclass(frozen=True)
class OccupancySnapshot:
    state: TableState
    raw_state: TableState
    matched_detections: list[DetectedPerson]
    pending_frames: int


class OccupancyEstimator(Protocol):
    def evaluate(self, detections: list[DetectedPerson]) -> OccupancySnapshot: ...


def build_detection_anchor_points(
    detection: DetectedPerson,
    vertical_offset_ratio: float,
    horizontal_offset_ratio: float,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    box_width = detection.x2 - detection.x1
    box_height = detection.y2 - detection.y1
    center_x = (detection.x1 + detection.x2) / 2
    anchor_y = detection.y2 - box_height * vertical_offset_ratio
    horizontal_offset = box_width * horizontal_offset_ratio
    clamped_anchor_y = int(round(min(max(anchor_y, detection.y1), detection.y2)))
    left_x = int(round(min(max(center_x - horizontal_offset, detection.x1), detection.x2)))
    center_anchor_x = int(round(center_x))
    right_x = int(round(min(max(center_x + horizontal_offset, detection.x1), detection.x2)))
    return (
        (left_x, clamped_anchor_y),
        (center_anchor_x, clamped_anchor_y),
        (right_x, clamped_anchor_y),
    )


@dataclass
class ThreePointOccupancyEstimator:
    table_zones: tuple[TableRoi, ...]
    confirmation_frames: int = 5
    anchor_vertical_offset_ratio: float = 0.15
    anchor_horizontal_offset_ratio: float = 0.15
    state: TableState = field(default=TableState.EMPTY, init=False)
    _pending_state: TableState | None = field(default=None, init=False, repr=False)
    _pending_frames: int = field(default=0, init=False, repr=False)

    def evaluate(self, detections: list[DetectedPerson]) -> OccupancySnapshot:
        matched_detections = [
            detection
            for detection in detections
            if self._is_detection_inside_zones(detection)
        ]
        raw_state = (
            TableState.OCCUPIED if matched_detections else TableState.EMPTY
        )
        self._apply_state_transition(raw_state)
        return OccupancySnapshot(
            state=self.state,
            raw_state=raw_state,
            matched_detections=matched_detections,
            pending_frames=self._pending_frames,
        )

    def _apply_state_transition(self, raw_state: TableState) -> None:
        if raw_state == self.state:
            self._reset_pending()
            return

        if self._pending_state != raw_state:
            self._start_pending(raw_state)
            return

        self._pending_frames += 1
        if self._pending_frames < self.confirmation_frames:
            return

        self.state = raw_state
        self._reset_pending()

    def _start_pending(self, state: TableState) -> None:
        self._pending_state = state
        self._pending_frames = 1

    def _reset_pending(self) -> None:
        self._pending_state = None
        self._pending_frames = 0

    def _is_detection_inside_zones(self, detection: DetectedPerson) -> bool:
        anchor_points = build_detection_anchor_points(
            detection=detection,
            vertical_offset_ratio=self.anchor_vertical_offset_ratio,
            horizontal_offset_ratio=self.anchor_horizontal_offset_ratio,
        )
        return any(
            self._count_points_inside_zone(anchor_points, zone) >= 2
            for zone in self.table_zones
        )

    def _count_points_inside_zone(
        self,
        anchor_points: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
        zone: TableRoi,
    ) -> int:
        return sum(
            1
            for point_x, point_y in anchor_points
            if zone.x <= point_x <= zone.x + zone.width
            and zone.y <= point_y <= zone.y + zone.height
        )

def resolve_confirmation_frames(
    confirmation_seconds: float,
    fps: float,
) -> int:
    return max(1, int(confirmation_seconds * fps))
