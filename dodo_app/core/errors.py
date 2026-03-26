class VideoProcessingError(Exception):
    pass


class VideoOpenError(VideoProcessingError):
    @classmethod
    def for_input(cls, path: str) -> "VideoOpenError":
        return cls(f"Unable to open input video: {path}")

    @classmethod
    def for_output(cls, path: str) -> "VideoOpenError":
        return cls(f"Unable to open output video: {path}")


class VideoReadError(VideoProcessingError):
    @classmethod
    def for_first_frame(cls, path: str) -> "VideoReadError":
        return cls(f"Unable to read the first frame from {path}")


class RoiConfigurationError(VideoProcessingError):
    @classmethod
    def invalid_selection(cls) -> "RoiConfigurationError":
        return cls("At least one valid ROI must be selected")

    @classmethod
    def missing_configuration(cls) -> "RoiConfigurationError":
        return cls("ROI is not configured. Pass --roi X Y W H multiple times or use --select-roi")
