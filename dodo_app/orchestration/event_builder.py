from __future__ import annotations

from dataclasses import dataclass, field

from ..state.events import TableEvent, TableEventType
from ..state.occupancy import OccupancySnapshot, TableState
from .context import FrameContext


@dataclass
class TableEventBuilder:
    _last_emitted_state: TableState = field(
        default=TableState.EMPTY,
        init=False,
        repr=False,
    )

    def build(
        self,
        snapshot: OccupancySnapshot,
        context: FrameContext,
    ) -> list[TableEvent]:
        if snapshot.state == self._last_emitted_state:
            return []
        self._last_emitted_state = snapshot.state
        if snapshot.state == TableState.OCCUPIED:
            return [
                TableEvent(
                    timestamp_sec=context.timestamp_sec,
                    frame_index=context.frame_index,
                    event_type=TableEventType.APPROACH_TO_TABLE,
                    state=snapshot.state,
                ),
                TableEvent(
                    timestamp_sec=context.timestamp_sec,
                    frame_index=context.frame_index,
                    event_type=TableEventType.TABLE_OCCUPIED,
                    state=snapshot.state,
                ),
            ]
        return [
            TableEvent(
                timestamp_sec=context.timestamp_sec,
                frame_index=context.frame_index,
                event_type=TableEventType.TABLE_EMPTY,
                state=snapshot.state,
            )
        ]
