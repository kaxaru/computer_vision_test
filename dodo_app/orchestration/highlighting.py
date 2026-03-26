from __future__ import annotations

from dataclasses import dataclass, field

from ..state.events import TableEvent, TableEventType


@dataclass
class TransitionHighlighter:
    highlight_frames: int
    _active_event: TableEventType | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _frames_left: int = field(
        default=0,
        init=False,
        repr=False,
    )

    @property
    def active_event(self) -> TableEventType | None:
        if self._frames_left <= 0:
            return None
        return self._active_event

    def update(self, events: list[TableEvent]) -> None:
        for event in events:
            if event.event_type in (
                TableEventType.APPROACH_TO_TABLE,
                TableEventType.TABLE_EMPTY,
            ):
                self._active_event = event.event_type
                self._frames_left = self.highlight_frames
                return

    def advance_frame(self) -> None:
        if self._frames_left <= 0:
            self._active_event = None
            return
        self._frames_left -= 1
        if self._frames_left <= 0:
            self._active_event = None
