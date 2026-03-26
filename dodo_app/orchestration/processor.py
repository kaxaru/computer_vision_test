from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from numpy.typing import NDArray

from ..core.config import TableRoi
from ..inference.detection import PersonDetector
from ..state.events import TableEvent
from ..state.occupancy import OccupancyEstimator
from .context import FrameContext
from .event_builder import TableEventBuilder
from .highlighting import TransitionHighlighter
from .rendering import FrameOverlayRenderer, OverlayStyle


@dataclass(frozen=True)
class FrameProcessingResult:
    frame: NDArray
    events: list[TableEvent]

class FrameProcessor(Protocol):
    def process(
        self,
        frame: NDArray,
        context: FrameContext,
    ) -> FrameProcessingResult: ...

@dataclass
class TableOccupancyFrameProcessor:
    table_zones: tuple[TableRoi, ...]
    person_detector: PersonDetector
    occupancy_estimator: OccupancyEstimator
    transition_highlight_frames: int = 1
    anchor_vertical_offset_ratio: float = 0.15
    anchor_horizontal_offset_ratio: float = 0.15
    style: OverlayStyle = field(
        default_factory=OverlayStyle,
    )
    _event_builder: TableEventBuilder = field(
        default_factory=TableEventBuilder,
        init=False,
        repr=False,
    )
    _transition_highlighter: TransitionHighlighter = field(
        init=False,
        repr=False,
    )
    _renderer: FrameOverlayRenderer = field(
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self._transition_highlighter = TransitionHighlighter(
            highlight_frames=self.transition_highlight_frames,
        )
        self._renderer = FrameOverlayRenderer(
            style=self.style,
            anchor_vertical_offset_ratio=self.anchor_vertical_offset_ratio,
            anchor_horizontal_offset_ratio=self.anchor_horizontal_offset_ratio,
        )

    def process(
        self,
        frame: NDArray,
        context: FrameContext,
    ) -> FrameProcessingResult:
        detections = self.person_detector.detect(frame)
        snapshot = self.occupancy_estimator.evaluate(detections)
        events = self._event_builder.build(snapshot, context)
        self._transition_highlighter.update(events)
        self._renderer.render(
            frame=frame,
            context=context,
            table_zones=self.table_zones,
            detections=detections,
            snapshot=snapshot,
            transition_event=self._transition_highlighter.active_event,
        )
        self._transition_highlighter.advance_frame()
        return FrameProcessingResult(frame=frame, events=events)
