"""Tool implementations behind the MCP server, backed by the SDK.

Pure functions over a CloudClient so they can be unit-tested with a
fake client; the stdio transport lives in server.py. Tool names and
shapes match docs/how-to/use-mcp.md.
"""

import base64
from collections.abc import Mapping
from typing import Protocol

from multivoice.models import (
    AudioOptions,
    CloneChallenge,
    CloneCreated,
    Job,
    ModelFamily,
    SynthesizeResponse,
    Usage,
    VoiceKind,
    VoiceList,
    download_audio,
)


class CloudClient(Protocol):
    """The SDK surface the tools need (satisfied by multivoice.Client)."""

    def synthesize(
        self,
        text: str,
        voice_id: str | None = None,
        *,
        language: str = "tg",
        model: ModelFamily | None = None,
        audio: AudioOptions | Mapping[str, object] | None = None,
        speed: float = 1.0,
        pitch: float = 0.0,
    ) -> SynthesizeResponse:
        """Synthesize speech synchronously."""
        ...

    def list_voices(
        self,
        *,
        language: str | None = None,
        kind: VoiceKind | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> VoiceList:
        """List preset voices and clones."""
        ...

    def create_clone(
        self,
        name: str,
        *,
        challenge_id: str | None = None,
        sample: bytes | None = None,
        consent_recording: bytes | None = None,
    ) -> CloneChallenge | CloneCreated:
        """Run the two-step consent cloning flow."""
        ...

    def get_job(self, job_id: str) -> Job:
        """Get job status."""
        ...

    def get_usage(self) -> Usage:
        """Get usage counters and limits."""
        ...


def synthesize(
    client: CloudClient,
    text: str,
    voice_id: str | None = None,
    language: str = "tg",
    model: ModelFamily | None = None,
    audio: AudioOptions | Mapping[str, object] | None = None,
    speed: float = 1.0,
    pitch: float = 0.0,
) -> dict[str, object]:
    """Synthesize speech; return the job reference and base64 audio.

    Args:
        client: Cloud API client.
        text: Text to speak (the only required field).
        voice_id: Voice to use; omitted takes the plan default.
        language: BCP 47 language tag.
        model: Model family; omitted takes the plan default.
        audio: Requested audio quality, validated against the plan.
        speed: Rate multiplier.
        pitch: Semitone offset.

    Returns:
        job_id, status, audio (base64 data plus quality), duration,
        and the signed audio_url.
    """
    result = client.synthesize(
        text, voice_id, language=language, model=model, audio=audio, speed=speed, pitch=pitch
    )
    content = download_audio(result.audio_url)
    audio_payload: dict[str, object] = {
        "data": base64.b64encode(content).decode("ascii"),
        **result.audio.model_dump(exclude_none=True),
    }
    return {
        "job_id": result.job_id,
        "status": result.status,
        "audio": audio_payload,
        "duration_seconds": result.duration_seconds,
        "audio_url": result.audio_url,
    }


def list_voices(
    client: CloudClient, language: str | None = None, kind: VoiceKind | None = None
) -> dict[str, object]:
    """List preset voices and your clones, optionally filtered."""
    page = client.list_voices(language=language, kind=kind)
    return {
        "voices": [
            voice.model_dump(exclude={"created_at"}, exclude_none=True) for voice in page.voices
        ]
    }


def clone_voice(
    client: CloudClient,
    name: str,
    challenge_id: str | None = None,
    sample: str | None = None,
    consent_recording: str | None = None,
) -> dict[str, object]:
    """Two-step consent cloning: challenge without recordings, create with them.

    Args:
        client: Cloud API client.
        name: Display name of the clone.
        challenge_id: From the challenge step.
        sample: Base64 WAV voice reference (3-15 s).
        consent_recording: Base64 WAV of the speaker reading the phrase.

    Returns:
        The consent challenge (step 1) or the created clone (step 2).
    """
    sample_bytes = base64.b64decode(sample) if sample is not None else None
    consent_bytes = base64.b64decode(consent_recording) if consent_recording is not None else None
    result = client.create_clone(
        name, challenge_id=challenge_id, sample=sample_bytes, consent_recording=consent_bytes
    )
    return result.model_dump()


def get_job(client: CloudClient, job_id: str) -> dict[str, object]:
    """Get synthesis job status; failed jobs include a problem object."""
    return client.get_job(job_id).model_dump(exclude_none=True)


def get_usage(client: CloudClient) -> dict[str, object]:
    """Get usage counters and plan limits (null limits mean unlimited)."""
    return client.get_usage().model_dump()
