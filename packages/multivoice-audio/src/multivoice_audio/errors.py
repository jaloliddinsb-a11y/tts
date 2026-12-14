"""Exception types for multivoice-audio."""


class AudioError(Exception):
    """Base error for all multivoice-audio failures."""


class RenderSpecError(AudioError):
    """Raised when an audio render specification is invalid or unsupported."""
