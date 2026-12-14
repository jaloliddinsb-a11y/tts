"""Typed models matching docs/reference/openapi.yaml."""

from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

AudioFormat = Literal["wav", "flac", "mp3", "opus", "pcm16"]
SpatialMode = Literal["mono", "stereo", "binaural", "surround_5_1"]
ModelFamily = Literal["multivoice-flow", "multivoice-lm"]
VoiceKind = Literal["preset", "clone"]
VoiceStatus = Literal["pending_verification", "ready", "rejected", "revoked"]
JobStatus = Literal["queued", "running", "succeeded", "failed"]

MAX_AUDIO_BYTES = 100 * 1024 * 1024
MAX_REDIRECTS = 5
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _download_url_allowed(url: httpx.URL) -> bool:
    if url.scheme == "https":
        return True
    return url.scheme == "http" and url.host in _LOCAL_HOSTS


def download_audio(
    url: str,
    *,
    timeout: float = 60.0,
    max_bytes: int = MAX_AUDIO_BYTES,
    max_redirects: int = MAX_REDIRECTS,
    transport: httpx.BaseTransport | None = None,
) -> bytes:
    """Download a signed audio URL with transport hardening.

    Requires https (plain http is allowed only for localhost), follows
    at most ``max_redirects`` redirects while re-checking the scheme on
    every hop, and streams the body, aborting once it exceeds
    ``max_bytes``.

    Args:
        url: Signed audio URL.
        timeout: Download timeout in seconds.
        max_bytes: Response size cap in bytes.
        max_redirects: Maximum number of redirects to follow.
        transport: Optional httpx transport (for tests).

    Returns:
        The response body.

    Raises:
        ValueError: On a disallowed scheme, too many redirects, or a
            response larger than the size cap.
        httpx.HTTPStatusError: If the download fails.
    """
    current = httpx.URL(url)
    with httpx.Client(timeout=timeout, follow_redirects=False, transport=transport) as client:
        for _ in range(max_redirects + 1):
            if not _download_url_allowed(current):
                raise ValueError("audio URL must use https (http is allowed only for localhost)")
            with client.stream("GET", current) as response:
                if response.has_redirect_location:
                    current = current.join(response.headers["Location"])
                    continue
                response.raise_for_status()
                chunks: list[bytes] = []
                size = 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(f"audio response exceeds the {max_bytes}-byte cap")
                    chunks.append(chunk)
                return b"".join(chunks)
    raise ValueError(f"audio download exceeded {max_redirects} redirects")


class AudioOptions(BaseModel):
    """Requested audio quality; omitted fields take plan defaults."""

    model_config = ConfigDict(extra="forbid")

    sample_rate: Literal[24000, 48000] | None = None
    channels: Literal[1, 2, 6] | None = None
    spatial: SpatialMode | None = None
    format: AudioFormat | None = None
    bit_depth: Literal[16, 24] | None = None


class SynthesizeRequest(BaseModel):
    """Body of POST /synthesize and POST /synthesize/stream."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    text: str
    voice_id: str | None = None
    language: str = "tg"
    model: ModelFamily | None = None
    audio: AudioOptions | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: float = Field(default=0.0, ge=-12.0, le=12.0)


class SynthesisUsage(BaseModel):
    """Metered usage of one synthesis."""

    characters: int
    audio_seconds: float


class SynthesizeResponse(BaseModel):
    """Result of a synchronous synthesis."""

    job_id: str
    status: Literal["succeeded"]
    audio_url: str
    audio: AudioOptions
    duration_seconds: float
    usage: SynthesisUsage

    def save(self, path: str | Path, timeout: float = 60.0) -> Path:
        """Download the signed audio URL to a local file.

        Args:
            path: Destination file path.
            timeout: Download timeout in seconds.

        Returns:
            The path written.

        Raises:
            httpx.HTTPStatusError: If the download fails.
            ValueError: On a disallowed scheme, too many redirects, or
                a response larger than the size cap (see download_audio).
        """
        data = download_audio(self.audio_url, timeout=timeout)
        destination = Path(path)
        destination.write_bytes(data)
        return destination


class StreamChunk(BaseModel):
    """One SSE ``audio`` event: base64 pcm16 data."""

    seq: int
    data: str
    sample_rate: int
    channels: int


class StreamDone(BaseModel):
    """The final SSE ``done`` event."""

    job_id: str
    duration_seconds: float
    audio_url: str


class Voice(BaseModel):
    """A preset voice or a consent-gated clone."""

    id: str
    name: str
    kind: VoiceKind
    languages: list[str]
    preview_url: str | None = None
    status: VoiceStatus
    created_at: str


class VoiceList(BaseModel):
    """A page of voices."""

    voices: list[Voice]
    next_cursor: str | None


class CloneChallenge(BaseModel):
    """Step 1 of cloning: the consent challenge to read aloud."""

    challenge_id: str
    consent_phrase: str
    expires_at: str


class CloneCreated(BaseModel):
    """Step 2 of cloning: verification pending."""

    voice_id: str
    status: Literal["pending_verification"]


class VoiceRevoked(BaseModel):
    """Revocation accepted; samples deleted by the deadline."""

    voice_id: str
    status: Literal["revoked"]
    deletion_deadline: str


class Problem(BaseModel):
    """RFC 9457 problem details with a stable MultiVoice code."""

    type: str
    title: str
    status: int
    detail: str | None = None
    instance: str | None = None
    code: str


class Job(BaseModel):
    """Synthesis job status."""

    job_id: str
    status: JobStatus
    created_at: str
    duration_seconds: float | None = None
    audio_url: str | None = None
    problem: Problem | None = None


class UsagePeriod(BaseModel):
    """Billing period boundaries (ISO 8601 strings)."""

    start: str
    end: str


class UsageLimits(BaseModel):
    """Current entitlements; None means unlimited (fair-use policy)."""

    requests_per_day: int | None = None
    concurrent_streams: int | None = None
    max_audio_seconds_per_request: int | None = None
    max_chars_per_request: int | None = None
    voice_clones_max: int | None = None


class Usage(BaseModel):
    """Usage counters and current plan limits."""

    plan: str
    period: UsagePeriod
    requests: int
    audio_seconds: float
    characters: int
    limits: UsageLimits
