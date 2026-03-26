from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .occupancy import TableState


class TableEventType(StrEnum):
    TABLE_EMPTY = "table_empty"
    TABLE_OCCUPIED = "table_occupied"
    APPROACH_TO_TABLE = "approach_to_table"


@dataclass(frozen=True)
class TableEvent:
    timestamp_sec: float
    frame_index: int
    event_type: TableEventType
    state: TableState
