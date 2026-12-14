import asyncio
import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from multivoice import (
    APIError,
    AsyncClient,
    AudioQualityNotAllowedError,
    AuthenticationError,
    Client,
    CloneChallenge,
    CloneCreated,
    InternalServerError,
    MultiVoiceError,
    NotFoundError,
    QuotaExceededError,
    RateLimitError,
    StreamChunk,
    StreamDone,
    SynthesizeResponse,
    TextTooLongError,
)
from multivoice.models import download_audio

SYNTHESIS_JSON: dict[str, Any] = {
    "job_id": "job_123",
    "status": "succeeded",
    "audio_url": "https://storage.example/signed.wav",
    "audio": {"format": "wav", "sample_rate": 48000, "channels": 2, "spatial": "stereo"},
    "duration_seconds": 1.8,
    "usage": {"characters": 12, "audio_seconds": 1.8},
}

USAGE_JSON: dict[str, Any] = {
    "plan": "free",
    "period": {"start": "2026-12-01T00:00:00Z", "end": "2027-01-01T00:00:00Z"},
    "requests": 3,
    "audio_seconds": 42,
    "characters": 300,
    "limits": {"requests_per_day": 5, "concurrent_streams": 1},
}


def _problem(code: str, status: int) -> dict[str, Any]:
    return {
        "type": f"urn:multivoice:problem:{code.replace('_', '-')}",
        "title": code,
        "status": status,
        "detail": f"{code} detail",
        "code": code,
    }


def _client(handler: Any, **kwargs: Any) -> Client:
    return Client(api_key="test-key", transport=httpx.MockTransport(handler), **kwargs)


def test_synthesize_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.url.path == "/api/v1/synthesize"
        body = json.loads(request.content)
        assert body["text"] == "Салом"
        assert body["language"] == "tg"
        assert body["voice_id"] == "voice_123"
        return httpx.Response(200, json=SYNTHESIS_JSON)

    result = _client(handler).synthesize("Салом", voice_id="voice_123")
    assert isinstance(result, SynthesizeResponse)
    assert result.job_id == "job_123"
    assert result.audio.sample_rate == 48000


def test_synthesize_audio_options_and_idempotency() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["idempotency-key"] == "key-1"
        body = json.loads(request.content)
        assert body["audio"] == {"format": "wav", "sample_rate": 48000}
        assert body["speed"] == 1.0
        return httpx.Response(200, json=SYNTHESIS_JSON)

    _client(handler).synthesize(
        "Салом",
        audio={"format": "wav", "sample_rate": 48000},
        idempotency_key="key-1",
    )


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MULTIVOICE_API_KEY", "env-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer env-key"
        return httpx.Response(200, json=SYNTHESIS_JSON)

    client = Client(transport=httpx.MockTransport(handler))
    client.synthesize("Салом")


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MULTIVOICE_API_KEY", raising=False)
    with pytest.raises(MultiVoiceError, match="API key"):
        Client()


def test_base_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MULTIVOICE_API_BASE_URL", "https://staging.example/api/v1")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "staging.example"
        return httpx.Response(200, json=SYNTHESIS_JSON)

    Client(api_key="k", transport=httpx.MockTransport(handler)).synthesize("Салом")


@pytest.mark.parametrize(
    ("code", "status", "error_cls"),
    [
        ("unauthorized", 401, AuthenticationError),
        ("audio_quality_not_allowed", 403, AudioQualityNotAllowedError),
        ("job_not_found", 404, NotFoundError),
        ("text_too_long", 422, TextTooLongError),
        ("quota_exceeded", 429, QuotaExceededError),
        ("rate_limited", 429, RateLimitError),
        ("internal_error", 500, InternalServerError),
    ],
)
def test_error_hierarchy(code: str, status: int, error_cls: type[APIError]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json=_problem(code, status),
            headers={"content-type": "application/problem+json"},
        )

    with pytest.raises(error_cls) as excinfo:
        _client(handler, max_retries=0).synthesize("Салом")
    assert excinfo.value.code == code
    assert excinfo.value.status_code == status


def test_retry_after_parsed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=_problem("rate_limited", 429), headers={"Retry-After": "2"})

    with pytest.raises(RateLimitError) as excinfo:
        _client(handler, max_retries=0).synthesize("Салом")
    assert excinfo.value.retry_after == 2.0


def test_retries_on_429_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("multivoice.client.time.sleep", sleeps.append)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429, json=_problem("rate_limited", 429), headers={"Retry-After": "0"}
            )
        return httpx.Response(200, json=SYNTHESIS_JSON)

    result = _client(handler, max_retries=2).synthesize("Салом")
    assert result.job_id == "job_123"
    assert calls["n"] == 2
    assert sleeps == [0.0]


def test_retries_on_5xx_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("multivoice.client.time.sleep", lambda _: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json=_problem("internal_error", 503))
        return httpx.Response(200, json=SYNTHESIS_JSON)

    _client(handler, max_retries=2).synthesize("Салом")
    assert calls["n"] == 2


def test_retries_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("multivoice.client.time.sleep", lambda _: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, json=_problem("internal_error", 503))

    with pytest.raises(InternalServerError):
        _client(handler, max_retries=1).synthesize("Салом")
    assert calls["n"] == 2


def test_non_problem_error_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="oops")

    with pytest.raises(APIError) as excinfo:
        _client(handler, max_retries=0).synthesize("Салом")
    assert excinfo.value.status_code == 500


def test_list_voices() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/voices"
        assert request.url.params["language"] == "tg"
        assert request.url.params["kind"] == "preset"
        return httpx.Response(
            200,
            json={
                "voices": [
                    {
                        "id": "voice_123",
                        "name": "Preset",
                        "kind": "preset",
                        "languages": ["tg"],
                        "status": "ready",
                        "created_at": "2026-12-14T10:00:00Z",
                    }
                ],
                "next_cursor": None,
            },
        )

    page = _client(handler).list_voices(language="tg", kind="preset")
    assert page.voices[0].id == "voice_123"
    assert page.next_cursor is None


def test_get_job_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/jobs/job_123":
            return httpx.Response(
                200,
                json={
                    "job_id": "job_123",
                    "status": "succeeded",
                    "created_at": "2026-12-14T11:59:00Z",
                    "duration_seconds": 1.8,
                    "audio_url": "https://storage.example/signed.wav",
                    "problem": None,
                },
            )
        assert request.url.path == "/api/v1/usage"
        return httpx.Response(200, json=USAGE_JSON)

    client = _client(handler)
    job = client.get_job("job_123")
    assert job.status == "succeeded"
    usage = client.get_usage()
    assert usage.plan == "free"
    assert usage.limits.requests_per_day == 5


def test_create_clone_two_steps() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/voices/clones"
        if b"chal_123" not in request.content:
            return httpx.Response(
                200,
                json={
                    "challenge_id": "chal_123",
                    "consent_phrase": "Ман розӣ ҳастам.",
                    "expires_at": "2026-12-14T12:00:00Z",
                },
            )
        assert b"sample.wav" in request.content
        assert b"consent.wav" in request.content
        return httpx.Response(202, json={"voice_id": "voice_456", "status": "pending_verification"})

    client = _client(handler)
    challenge = client.create_clone("My voice")
    assert isinstance(challenge, CloneChallenge)
    created = client.create_clone(
        "My voice",
        challenge_id=challenge.challenge_id,
        sample=b"RIFF-sample",
        consent_recording=b"RIFF-consent",
    )
    assert isinstance(created, CloneCreated)
    assert created.voice_id == "voice_456"


def test_create_clone_requires_recordings_with_challenge() -> None:
    client = _client(lambda request: httpx.Response(200))
    with pytest.raises(MultiVoiceError, match="sample"):
        client.create_clone("My voice", challenge_id="chal_123")


def test_delete_voice() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "DELETE"
        assert request.url.path == "/api/v1/voices/voice_456"
        return httpx.Response(
            202,
            json={
                "voice_id": "voice_456",
                "status": "revoked",
                "deletion_deadline": "2027-01-13T12:00:00Z",
            },
        )

    revoked = _client(handler).delete_voice("voice_456")
    assert revoked.status == "revoked"


_SSE_BODY = (
    'event: audio\ndata: {"seq":0,"data":"AAAA","sample_rate":24000,"channels":1}\n\n'
    'event: done\ndata: {"job_id":"job_123","duration_seconds":1.8,'
    '"audio_url":"https://storage.example/signed.wav"}\n\n'
)


def test_stream_yields_chunks_then_done() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/synthesize/stream"
        return httpx.Response(200, text=_SSE_BODY, headers={"content-type": "text/event-stream"})

    events = list(_client(handler).stream("Салом", voice_id="voice_123"))
    assert len(events) == 2
    assert isinstance(events[0], StreamChunk)
    assert events[0].seq == 0
    assert isinstance(events[1], StreamDone)
    assert events[1].job_id == "job_123"


def test_stream_error_event_raises() -> None:
    body = f"event: error\ndata: {json.dumps(_problem('quota_exceeded', 429))}\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    with pytest.raises(QuotaExceededError):
        list(_client(handler).stream("Салом"))


def test_stream_http_error_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=_problem("quota_exceeded", 429))

    with pytest.raises(QuotaExceededError):
        list(_client(handler, max_retries=0).stream("Салом"))


def _patch_download_transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    real_client = httpx.Client

    def factory(**kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(httpx, "Client", factory)


def test_save_downloads_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://storage.example/signed.wav"
        return httpx.Response(200, content=b"RIFF-audio")

    _patch_download_transport(monkeypatch, handler)
    result = SynthesizeResponse.model_validate(SYNTHESIS_JSON)
    path = result.save(tmp_path / "speech.wav")
    assert path.read_bytes() == b"RIFF-audio"


def test_download_rejects_plain_http() -> None:
    with pytest.raises(ValueError, match="https"):
        download_audio("http://storage.example/signed.wav")


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_download_allows_http_on_localhost(host: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"RIFF-audio")

    data = download_audio(f"http://{host}:8000/signed.wav", transport=httpx.MockTransport(handler))
    assert data == b"RIFF-audio"


def test_download_follows_https_redirect() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/signed.wav":
            return httpx.Response(302, headers={"Location": "https://storage.example/final.wav"})
        return httpx.Response(200, content=b"RIFF-audio")

    data = download_audio(
        "https://storage.example/signed.wav", transport=httpx.MockTransport(handler)
    )
    assert data == b"RIFF-audio"


def test_download_rejects_http_redirect_hop() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://storage.example/final.wav"})

    with pytest.raises(ValueError, match="https"):
        download_audio("https://storage.example/signed.wav", transport=httpx.MockTransport(handler))


def test_download_limits_redirects() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(302, headers={"Location": "https://storage.example/next.wav"})

    with pytest.raises(ValueError, match="redirects"):
        download_audio(
            "https://storage.example/signed.wav",
            max_redirects=2,
            transport=httpx.MockTransport(handler),
        )
    assert calls["n"] == 3


def test_download_caps_response_size() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 100)

    with pytest.raises(ValueError, match="cap"):
        download_audio(
            "https://storage.example/signed.wav",
            max_bytes=10,
            transport=httpx.MockTransport(handler),
        )


def test_retry_after_http_date() -> None:
    retry_at = format_datetime(datetime.now(UTC) + timedelta(seconds=120))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429, json=_problem("rate_limited", 429), headers={"Retry-After": retry_at}
        )

    with pytest.raises(RateLimitError) as excinfo:
        _client(handler, max_retries=0).synthesize("Салом")
    assert excinfo.value.retry_after is not None
    assert 118.0 <= excinfo.value.retry_after <= 120.0


def test_retry_after_past_http_date_clamps_to_zero() -> None:
    retry_at = format_datetime(datetime.now(UTC) - timedelta(seconds=60))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429, json=_problem("rate_limited", 429), headers={"Retry-After": retry_at}
        )

    with pytest.raises(RateLimitError) as excinfo:
        _client(handler, max_retries=0).synthesize("Салом")
    assert excinfo.value.retry_after == 0.0


def test_retry_after_http_date_drives_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("multivoice.client.time.sleep", sleeps.append)
    now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return now

    monkeypatch.setattr("multivoice.errors.datetime", FrozenDatetime)
    retry_at = format_datetime(now + timedelta(seconds=2))
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429, json=_problem("rate_limited", 429), headers={"Retry-After": retry_at}
            )
        return httpx.Response(200, json=SYNTHESIS_JSON)

    _client(handler, max_retries=1).synthesize("Салом")
    assert sleeps == [2.0]


def test_retry_after_invalid_falls_back_to_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("multivoice.client.time.sleep", sleeps.append)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429, json=_problem("rate_limited", 429), headers={"Retry-After": "soon"}
            )
        return httpx.Response(200, json=SYNTHESIS_JSON)

    _client(handler, max_retries=1).synthesize("Салом")
    assert sleeps == [0.5]


def test_async_client_synthesize_and_stream() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/synthesize/stream":
            return httpx.Response(
                200, text=_SSE_BODY, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=SYNTHESIS_JSON)

    async def run() -> tuple[SynthesizeResponse, list[StreamChunk | StreamDone]]:
        async with AsyncClient(
            api_key="test-key", transport=httpx.MockTransport(handler)
        ) as client:
            result = await client.synthesize("Салом", voice_id="voice_123")
            events = [event async for event in client.stream("Салом")]
            return result, events

    result, events = asyncio.run(run())
    assert result.job_id == "job_123"
    assert len(events) == 2


def test_async_client_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=USAGE_JSON)

    async def run() -> str:
        client = AsyncClient(api_key="test-key", transport=httpx.MockTransport(handler))
        usage = await client.get_usage()
        await client.aclose()
        return usage.plan

    assert asyncio.run(run()) == "free"
