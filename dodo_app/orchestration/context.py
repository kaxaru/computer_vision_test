from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameContext:
    frame_index: int
    timestamp_sec: float
