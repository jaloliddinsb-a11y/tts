import asyncio
import base64
from collections.abc import Mapping
from functools import partial
from typing import Any

import httpx
import pytest
from mcp.types import CallToolResult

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
)
from multivoice_mcp import build_server, tools

SYNTHESIS_JSON: dict[str, Any] = {
    "job_id": "job_123",
    "status": "succeeded",
    "audio_url": "https://storage.example/signed.wav",
    "audio": {"format": "wav", "sample_rate": 48000, "channels": 2, "spatial": "stereo"},
    "duration_seconds": 1.8,
    "usage": {"characters": 12, "audio_seconds": 1.8},
}

VOICE_JSON: dict[str, Any] = {
    "id": "voice_123",
    "name": "Preset voice",
    "kind": "preset",
    "languages": ["tg"],
    "preview_url": "https://storage.example/preview",
    "status": "ready",
    "created_at": "2026-12-14T10:00:00Z",
}

USAGE_JSON: dict[str, Any] = {
    "plan": "pro",
    "period": {"start": "2026-12-01T00:00:00Z", "end": "2027-01-01T00:00:00Z"},
    "requests": 120,
    "audio_seconds": 5400,
    "characters": 90000,
    "limits": {"requests_per_day": None, "concurrent_streams": 1},
}


class FakeClient:
    """Records calls and returns canned SDK models."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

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
        self.calls.append(("synthesize", {"text": text, "language": language}))
        return SynthesizeResponse.model_validate(SYNTHESIS_JSON)

    def list_voices(
        self,
        *,
        language: str | None = None,
        kind: VoiceKind | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> VoiceList:
        self.calls.append(("list_voices", {"language": language, "kind": kind}))
        return VoiceList.model_validate({"voices": [VOICE_JSON], "next_cursor": None})

    def create_clone(
        self,
        name: str,
        *,
        challenge_id: str | None = None,
        sample: bytes | None = None,
        consent_recording: bytes | None = None,
    ) -> CloneChallenge | CloneCreated:
        self.calls.append(("create_clone", {"name": name, "sample": sample}))
        if challenge_id is None:
            return CloneChallenge(
                challenge_id="chal_123",
                consent_phrase="Ман розӣ ҳастам.",
                expires_at="2026-12-14T12:00:00Z",
            )
        return CloneCreated(voice_id="voice_456", status="pending_verification")

    def get_job(self, job_id: str) -> Job:
        self.calls.append(("get_job", {"job_id": job_id}))
        return Job(
            job_id=job_id,
            status="succeeded",
            created_at="2026-12-14T11:59:00Z",
            duration_seconds=1.8,
            audio_url="https://storage.example/signed.wav",
        )

    def get_usage(self) -> Usage:
        self.calls.append(("get_usage", {}))
        return Usage.model_validate(USAGE_JSON)


def _patch_download_transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    real_client = httpx.Client

    def factory(**kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx, "Client", factory)


def test_synthesize_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://storage.example/signed.wav"
        return httpx.Response(200, content=b"RIFF-audio")

    _patch_download_transport(monkeypatch, handler)
    client = FakeClient()
    result = tools.synthesize(client, "Салом, ҷаҳон!", voice_id="voice_123")
    assert result["job_id"] == "job_123"
    assert result["status"] == "succeeded"
    assert result["audio_url"] == "https://storage.example/signed.wav"
    audio = result["audio"]
    assert isinstance(audio, dict)
    assert audio["data"] == base64.b64encode(b"RIFF-audio").decode("ascii")
    assert audio["sample_rate"] == 48000
    assert client.calls[0][1]["language"] == "tg"


def test_synthesize_tool_rejects_insecure_audio_url() -> None:
    class InsecureClient(FakeClient):
        def synthesize(self, *args: Any, **kwargs: Any) -> SynthesizeResponse:
            result = super().synthesize(*args, **kwargs)
            return result.model_copy(update={"audio_url": "http://storage.example/signed.wav"})

    with pytest.raises(ValueError, match="https"):
        tools.synthesize(InsecureClient(), "Салом")


def test_synthesize_tool_caps_audio_size(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 200)

    _patch_download_transport(monkeypatch, handler)
    real_download = tools.download_audio
    monkeypatch.setattr(tools, "download_audio", partial(real_download, max_bytes=100))
    with pytest.raises(ValueError, match="cap"):
        tools.synthesize(FakeClient(), "Салом")


def test_list_voices_tool() -> None:
    client = FakeClient()
    result = tools.list_voices(client, language="tg", kind="preset")
    voices = result["voices"]
    assert isinstance(voices, list)
    assert voices[0]["id"] == "voice_123"
    assert "created_at" not in voices[0]
    assert client.calls[0] == ("list_voices", {"language": "tg", "kind": "preset"})


def test_clone_voice_challenge_step() -> None:
    result = tools.clone_voice(FakeClient(), "My voice")
    assert result["challenge_id"] == "chal_123"
    assert "consent_phrase" in result


def test_clone_voice_creation_step() -> None:
    client = FakeClient()
    sample = base64.b64encode(b"RIFF-sample").decode("ascii")
    consent = base64.b64encode(b"RIFF-consent").decode("ascii")
    result = tools.clone_voice(
        client, "My voice", challenge_id="chal_123", sample=sample, consent_recording=consent
    )
    assert result == {"voice_id": "voice_456", "status": "pending_verification"}
    assert client.calls[0][1]["sample"] == b"RIFF-sample"


def test_get_job_tool() -> None:
    result = tools.get_job(FakeClient(), "job_123")
    assert result["job_id"] == "job_123"
    assert result["status"] == "succeeded"
    assert "problem" not in result


def test_get_usage_tool() -> None:
    result = tools.get_usage(FakeClient())
    assert result["plan"] == "pro"
    limits = result["limits"]
    assert isinstance(limits, dict)
    assert limits["requests_per_day"] is None


def test_build_server_registers_all_tools() -> None:
    server = build_server(FakeClient())
    registered = asyncio.run(server.list_tools())
    names = {tool.name for tool in registered}
    assert names == {"synthesize", "list_voices", "clone_voice", "get_job", "get_usage"}


def test_call_tool_through_server() -> None:
    client = FakeClient()
    server = build_server(client)
    result = asyncio.run(server.call_tool("get_usage", {}))
    assert isinstance(result, CallToolResult)
    assert not result.is_error
    assert result.structured_content["plan"] == "pro"
    assert client.calls == [("get_usage", {})]
