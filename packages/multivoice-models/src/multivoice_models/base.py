"""Model interfaces shared by both families and the shared components.

Interfaces only: no torch import here. Concrete implementations arrive
with the training recipes (torch is the optional ``train`` extra).
Audio is exchanged as little-endian signed 16-bit PCM bytes.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SynthesisRequest:
    """One synthesis request, independent of the serving transport.

    Attributes:
        text: Input text in the given language.
        language: BCP 47 language tag (language token/embedding).
        voice_id: Preset or cloned voice identifier, if any.
        model: Model family name.
        speed: Rate multiplier.
        pitch: Semitone offset.
        sample_rate: Base synthesis sample rate in Hz.
    """

    text: str
    language: str = "tg"
    voice_id: str | None = None
    model: str = "multivoice-flow"
    speed: float = 1.0
    pitch: float = 0.0
    sample_rate: int = 24000


@dataclass(frozen=True)
class AudioChunk:
    """A streamed piece of synthesized audio.

    Attributes:
        seq: 0-based chunk sequence number.
        data: Little-endian signed 16-bit PCM samples.
        sample_rate: Sample rate in Hz.
        channels: Channel count (1 for base synthesis).
    """

    seq: int
    data: bytes
    sample_rate: int
    channels: int = 1


class AcousticModel(Protocol):
    """A model family that turns text into streamed audio."""

    name: str

    def synthesize(self, request: SynthesisRequest) -> Iterator[AudioChunk]:
        """Yield audio chunks in order for the request."""
        ...


class Vocoder(Protocol):
    """Mel spectrogram to waveform (Vocos-style iSTFT)."""

    def mel_to_audio(self, mel: Sequence[Sequence[float]], sample_rate: int = 24000) -> AudioChunk:
        """Decode a log-mel spectrogram (frames x bins) into audio."""
        ...


class SpeakerEncoder(Protocol):
    """Speaker embeddings for cloning, similarity eval, and consent checks."""

    def embed(self, audio: bytes, sample_rate: int) -> tuple[float, ...]:
        """Return the speaker embedding of a PCM16 audio sample."""
        ...


class Watermarker(Protocol):
    """Imperceptible watermark applied to every output (AudioSeal)."""

    def watermark(self, chunk: AudioChunk) -> AudioChunk:
        """Return the chunk with the watermark embedded."""
        ...

    def detect(self, chunk: AudioChunk) -> bool:
        """Return whether the watermark is detected in the chunk."""
        ...
