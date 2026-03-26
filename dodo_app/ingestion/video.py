from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from ..core.errors import VideoOpenError


@dataclass(frozen=True)
class VideoMetadata:
    fps: float
    width: int
    height: int
    frame_count: int

def open_video_capture(video_path: str) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise VideoOpenError.for_input(video_path)
    return capture

def read_video_metadata(capture: cv2.VideoCapture) -> VideoMetadata:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    return VideoMetadata(
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
    )

def create_video_writer(output_path: str, metadata: VideoMetadata) -> cv2.VideoWriter:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        output_path, fourcc,
        metadata.fps, (metadata.width, metadata.height)
    )
    if not writer.isOpened():
        raise VideoOpenError.for_output(output_path)
    return writer
