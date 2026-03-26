from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
from dodo_app.errors import VideoOpenError
from dodo_app.logger import configure_logging
from dodo_app.video import open_video_capture, read_video_metadata
from loguru import logger


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="split_video",
        description="Split a source video into fixed-size samples",
    )
    parser.add_argument(
        "--video",
        default="data/видео 1.mp4",
        help="Path to the input video file",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=int,
        default=60,
        help="Length of each output sample in seconds",
    )
    return parser.parse_args(argv)

def build_output_path(video_path: Path, chunk_index: int) -> Path:
    return video_path.with_name(f"{video_path.stem}_sample_{chunk_index:02d}{video_path.suffix}")

def create_chunk_writer(
    output_path: Path,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise VideoOpenError.for_output(str(output_path))
    return writer

def split_video(video_path: Path, chunk_seconds: int) -> list[Path]:
    capture = open_video_capture(str(video_path))
    metadata = read_video_metadata(capture)
    frames_per_chunk = int(metadata.fps * chunk_seconds)
    saved_paths: list[Path] = []
    writer: cv2.VideoWriter | None = None
    frame_index = 0
    chunk_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frames_per_chunk == 0:
                if writer is not None:
                    writer.release()
                chunk_index += 1
                output_path = build_output_path(video_path, chunk_index)
                writer = create_chunk_writer(
                    output_path=output_path,
                    fps=metadata.fps,
                    width=metadata.width,
                    height=metadata.height,
                )
                saved_paths.append(output_path)
                logger.info("Started sample {} -> {}", chunk_index, output_path)
            if writer is None:
                raise VideoOpenError.for_output(str(video_path))
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    logger.info(
        "Split finished: source={} samples={} frames={} chunk_seconds={}",
        video_path,
        len(saved_paths),
        frame_index,
        chunk_seconds,
    )
    return saved_paths


def main(argv: Sequence[str] | None = None) -> None:
    configure_logging()
    args = parse_args(argv)
    video_path = Path(args.video).expanduser().resolve()
    chunk_seconds = args.chunk_seconds
    split_video(video_path=video_path, chunk_seconds=chunk_seconds)

if __name__ == "__main__":
    main()
