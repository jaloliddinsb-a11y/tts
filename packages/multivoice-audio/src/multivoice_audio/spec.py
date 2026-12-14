"""Audio render specification (matches the API/MCP ``audio`` object)."""

from dataclasses import dataclass
from typing import Literal

from multivoice_audio.errors import RenderSpecError

SpatialMode = Literal["mono", "stereo"]
AudioFormat = Literal["wav", "flac", "mp3", "opus", "pcm16"]


@dataclass(frozen=True)
class AudioRenderSpec:
    """Requested output quality for the audio-render stage.

    Attributes:
        sample_rate: Output rate in Hz (24000 or 48000).
        channels: Channel count; must match ``spatial``.
        spatial: Spatial rendering mode. ``binaural`` and ``surround_5_1``
            are planned for Phase 2 and not accepted here.
        bit_depth: 16 or 24 (applies to wav/flac/pcm16 at encode time).
        format: Container/codec; encoding itself is a later stage.
        loudness_lufs: Loudness target (EBU R128 approximation).
        true_peak_dbtp: True-peak ceiling in dBTP.
    """

    sample_rate: int = 24000
    channels: int = 1
    spatial: SpatialMode = "mono"
    bit_depth: int = 16
    format: AudioFormat = "wav"
    loudness_lufs: float = -16.0
    true_peak_dbtp: float = -1.0

    def __post_init__(self) -> None:
        """Validate the specification."""
        if self.sample_rate not in (24000, 48000):
            raise RenderSpecError("sample_rate must be 24000 or 48000")
        if self.bit_depth not in (16, 24):
            raise RenderSpecError("bit_depth must be 16 or 24")
        if self.spatial not in ("mono", "stereo"):
            raise RenderSpecError(
                f"spatial mode {self.spatial!r} is not supported yet; "
                "binaural and surround_5_1 are planned for Phase 2"
            )
        expected_channels = 1 if self.spatial == "mono" else 2
        if self.channels != expected_channels:
            raise RenderSpecError(
                f"channels={self.channels} does not match spatial={self.spatial!r} "
                f"(expected {expected_channels})"
            )
