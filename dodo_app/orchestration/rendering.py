from __future__ import annotations

from dataclasses import dataclass

import cv2
from numpy.typing import NDArray

from ..core.config import TableRoi
from ..inference.detection import DetectedPerson
from ..state.events import TableEventType
from ..state.occupancy import (
    OccupancySnapshot,
    TableState,
    build_detection_anchor_points,
)
from .context import FrameContext


@dataclass(frozen=True)
class OverlayStyle:
    label: str = "TABLE ZONES"
    empty_roi_color: tuple[int, int, int] = (0, 255, 0)
    occupied_roi_color: tuple[int, int, int] = (0, 0, 255)
    approach_color: tuple[int, int, int] = (0, 255, 255)
    table_empty_transition_color: tuple[int, int, int] = (255, 0, 0)
    matched_person_color: tuple[int, int, int] = (0, 0, 255)
    unmatched_person_color: tuple[int, int, int] = (0, 140, 255)
    hud_text_color: tuple[int, int, int] = (255, 255, 255)


@dataclass(frozen=True)
class FrameOverlayRenderer:
    style: OverlayStyle
    anchor_vertical_offset_ratio: float = 0.15
    anchor_horizontal_offset_ratio: float = 0.15

    def render(
        self,
        frame: NDArray,
        context: FrameContext,
        table_zones: tuple[TableRoi, ...],
        detections: list[DetectedPerson],
        snapshot: OccupancySnapshot,
        transition_event: TableEventType | None,
    ) -> None:
        roi_color = self._resolve_roi_color(snapshot.state)
        self._draw_zones(frame, table_zones, roi_color)
        self._draw_transition_overlay(frame, table_zones, transition_event)
        self._draw_table_state(frame, snapshot.state, roi_color)
        self._draw_detections(frame, detections, snapshot)
        self._draw_hud(frame, context, detections, snapshot, roi_color)

    def _draw_zones(
        self,
        frame: NDArray,
        table_zones: tuple[TableRoi, ...],
        roi_color: tuple[int, int, int],
    ) -> None:
        for zone_index, zone in enumerate(table_zones, start=1):
            cv2.rectangle(
                frame,
                (zone.x, zone.y),
                (zone.x + zone.width, zone.y + zone.height),
                roi_color,
                2,
            )
            cv2.putText(
                frame,
                f"ZONE {zone_index}",
                (zone.x, max(20, zone.y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                roi_color,
                2,
            )

    def _draw_transition_overlay(
        self,
        frame: NDArray,
        table_zones: tuple[TableRoi, ...],
        transition_event: TableEventType | None,
    ) -> None:
        if transition_event is None:
            return
        transition_color = self._resolve_transition_color(transition_event)
        transition_label = self._resolve_transition_label(transition_event)
        for zone in table_zones:
            cv2.rectangle(
                frame,
                (zone.x, zone.y),
                (zone.x + zone.width, zone.y + zone.height),
                transition_color,
                4,
            )
        cv2.putText(
            frame,
            transition_label,
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            transition_color,
            2,
        )

    def _draw_table_state(
        self,
        frame: NDArray,
        state: TableState,
        roi_color: tuple[int, int, int],
    ) -> None:
        cv2.putText(
            frame,
            f"{self.style.label} [{state}]",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            roi_color,
            2,
        )

    def _draw_detections(
        self,
        frame: NDArray,
        detections: list[DetectedPerson],
        snapshot: OccupancySnapshot,
    ) -> None:
        for detection in detections:
            detection_color = self._resolve_detection_color(detection, snapshot)
            cv2.rectangle(
                frame,
                (detection.x1, detection.y1),
                (detection.x2, detection.y2),
                detection_color,
                2,
            )
            for anchor_x, anchor_y in build_detection_anchor_points(
                detection=detection,
                vertical_offset_ratio=self.anchor_vertical_offset_ratio,
                horizontal_offset_ratio=self.anchor_horizontal_offset_ratio,
            ):
                cv2.circle(
                    frame,
                    (anchor_x, anchor_y),
                    4,
                    detection_color,
                    -1,
                )
            cv2.putText(
                frame,
                self._build_detection_label(detection),
                (detection.x1, max(20, detection.y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                detection_color,
                2,
            )

    def _draw_hud(
        self,
        frame: NDArray,
        context: FrameContext,
        detections: list[DetectedPerson],
        snapshot: OccupancySnapshot,
        roi_color: tuple[int, int, int],
    ) -> None:
        cv2.putText(
            frame,
            (
                f"frame={context.frame_index} "
                f"time={context.timestamp_sec:.2f}s "
                f"persons={len(detections)} "
                f"matched={len(snapshot.matched_detections)}"
            ),
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            self.style.hud_text_color,
            2,
        )
        cv2.putText(
            frame,
            (
                f"state={snapshot.state} "
                f"raw={snapshot.raw_state} "
                f"pending={snapshot.pending_frames}"
            ),
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            roi_color,
            2,
        )

    def _resolve_roi_color(self, state: TableState) -> tuple[int, int, int]:
        if state == TableState.OCCUPIED:
            return self.style.occupied_roi_color
        return self.style.empty_roi_color

    def _resolve_detection_color(
        self,
        detection: DetectedPerson,
        snapshot: OccupancySnapshot,
    ) -> tuple[int, int, int]:
        if detection in snapshot.matched_detections:
            return self.style.matched_person_color
        return self.style.unmatched_person_color

    def _build_detection_label(self, detection: DetectedPerson) -> str:
        if detection.track_id is None:
            return f"person {detection.confidence:.2f}"
        return f"person #{detection.track_id} {detection.confidence:.2f}"

    def _resolve_transition_color(
        self,
        event_type: TableEventType,
    ) -> tuple[int, int, int]:
        if event_type == TableEventType.APPROACH_TO_TABLE:
            return self.style.approach_color
        return self.style.table_empty_transition_color

    def _resolve_transition_label(self, event_type: TableEventType) -> str:
        if event_type == TableEventType.APPROACH_TO_TABLE:
            return "APPROACH"
        return "TABLE_EMPTY"
