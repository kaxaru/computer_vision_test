from __future__ import annotations

import cv2
from numpy.typing import NDArray

from ..core.config import AppConfig, TableRoi
from ..core.errors import RoiConfigurationError
from ..core.settings import get_int_setting

MAX_PREVIEW_WIDTH = get_int_setting("ROI_PREVIEW_MAX_WIDTH", 1600)
MAX_PREVIEW_HEIGHT = get_int_setting("ROI_PREVIEW_MAX_HEIGHT", 900)


def _build_preview_frame(frame: NDArray) -> tuple[NDArray, float]:
    frame_height, frame_width = frame.shape[:2]
    scale = min(
        MAX_PREVIEW_WIDTH / frame_width,
        MAX_PREVIEW_HEIGHT / frame_height,
        1.0,
    )
    if scale == 1.0:
        return frame, scale
    preview_width = int(frame_width * scale)
    preview_height = int(frame_height * scale)
    preview_frame = cv2.resize(
        frame,
        (preview_width, preview_height),
        interpolation=cv2.INTER_AREA,
    )
    return preview_frame, scale


def _select_single_zone(frame: NDArray, window_name: str) -> TableRoi | None:
    preview_frame, scale = _build_preview_frame(frame)
    x, y, width, height = cv2.selectROI(
        window_name,
        preview_frame,
        fromCenter=False,
        showCrosshair=True,
    )
    cv2.destroyWindow(window_name)
    if width <= 0 or height <= 0:
        return None
    return TableRoi(
        x=int(x / scale),
        y=int(y / scale),
        width=int(width / scale),
        height=int(height / scale),
    )


def resolve_table_zones(
    frame: NDArray,
    config: AppConfig,
) -> tuple[TableRoi, ...]:
    if config.select_roi:
        zones: list[TableRoi] = []
        zone_index = 1
        while True:
            window_name = f"Select table zone {zone_index}"
            zone = _select_single_zone(frame, window_name)
            if zone is None:
                break
            zones.append(zone)
            zone_index += 1
        if not zones:
            raise RoiConfigurationError.invalid_selection()
        return tuple(zones)

    if config.table_zones is not None:
        return config.table_zones

    raise RoiConfigurationError.missing_configuration()
