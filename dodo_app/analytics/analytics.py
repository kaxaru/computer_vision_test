from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import pandas as pd

from ..state.events import TableEvent, TableEventType


@dataclass(frozen=True)
class AnalyticsSummary:
    events_count: int
    valid_intervals_count: int
    average_delay_sec: float | None
    occupied_intervals_count: int
    average_occupied_duration_sec: float | None


@dataclass(frozen=True)
class ReportEvent:
    event_type: str
    timestamp_sec: float
    frame_index: int
    state: str


@dataclass(frozen=True)
class AnalyticsReport:
    summary: AnalyticsSummary
    events: list[ReportEvent]


def build_events_dataframe(events: list[TableEvent]) -> pd.DataFrame:
    rows = [
        {
            "timestamp_sec": event.timestamp_sec,
            "frame_index": event.frame_index,
            "event_type": event.event_type.value,
            "state": event.state.value,
        }
        for event in events
    ]
    return pd.DataFrame(
        rows,
        columns=["timestamp_sec", "frame_index", "event_type", "state"],
    )


def calculate_analytics_summary(events_df: pd.DataFrame) -> AnalyticsSummary:
    if events_df.empty:
        return AnalyticsSummary(
            events_count=0,
            valid_intervals_count=0,
            average_delay_sec=None,
            occupied_intervals_count=0,
            average_occupied_duration_sec=None,
        )

    ordered_events = events_df.sort_values(
        by=["frame_index", "timestamp_sec"],
        kind="stable",
    ).reset_index(drop=True)
    empty_events = ordered_events[
        ordered_events["event_type"] == TableEventType.TABLE_EMPTY.value
    ]
    approach_events = ordered_events[
        ordered_events["event_type"] == TableEventType.APPROACH_TO_TABLE.value
    ]
    intervals: list[float] = []
    approach_index = 0
    approach_timestamps = approach_events["timestamp_sec"].tolist()

    for empty_timestamp in empty_events["timestamp_sec"].tolist():
        while (
            approach_index < len(approach_timestamps)
            and approach_timestamps[approach_index] <= empty_timestamp
        ):
            approach_index += 1
        if approach_index >= len(approach_timestamps):
            break
        intervals.append(approach_timestamps[approach_index] - empty_timestamp)
        approach_index += 1

    average_delay_sec = (
        sum(intervals) / len(intervals) if intervals else None
    )
    occupied_events = ordered_events[
        ordered_events["event_type"] == TableEventType.TABLE_OCCUPIED.value
    ]
    occupied_durations: list[float] = []
    empty_index = 0
    empty_timestamps = empty_events["timestamp_sec"].tolist()

    for occupied_timestamp in occupied_events["timestamp_sec"].tolist():
        while (
            empty_index < len(empty_timestamps)
            and empty_timestamps[empty_index] <= occupied_timestamp
        ):
            empty_index += 1
        if empty_index >= len(empty_timestamps):
            break
        occupied_durations.append(empty_timestamps[empty_index] - occupied_timestamp)
        empty_index += 1

    average_occupied_duration_sec = (
        sum(occupied_durations) / len(occupied_durations)
        if occupied_durations
        else None
    )
    return AnalyticsSummary(
        events_count=len(ordered_events),
        valid_intervals_count=len(intervals),
        average_delay_sec=average_delay_sec,
        occupied_intervals_count=len(occupied_durations),
        average_occupied_duration_sec=average_occupied_duration_sec,
    )


def build_report_events(events: list[TableEvent]) -> list[ReportEvent]:
    ordered_events = sorted(
        events,
        key=lambda event: (event.frame_index, event.timestamp_sec),
    )
    return [
        ReportEvent(
            event_type=event.event_type.value,
            timestamp_sec=event.timestamp_sec,
            frame_index=event.frame_index,
            state=event.state.value,
        )
        for event in ordered_events
    ]


def save_report_json(
    report_path: Path,
    summary: AnalyticsSummary,
    events: list[TableEvent],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = AnalyticsReport(
        summary=summary,
        events=build_report_events(events),
    )
    report_path.write_text(
        json.dumps(asdict(report), indent=2),
        encoding="utf-8",
    )
