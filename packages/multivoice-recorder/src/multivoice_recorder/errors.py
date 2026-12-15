"""Exception types for the recording kit."""


class MultivoiceRecorderError(Exception):
    """Base class for all recording-kit errors."""


class SessionError(MultivoiceRecorderError):
    """A session manifest, take, or progress file is invalid or missing."""


class CaptureError(MultivoiceRecorderError):
    """Audio capture failed or the capture extra is not installed."""


class InvalidAudioError(MultivoiceRecorderError):
    """Samples are empty, non-finite, or have an unusable shape or format."""
