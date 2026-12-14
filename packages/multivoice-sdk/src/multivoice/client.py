"""Synchronous and asynchronous clients of the MultiVoice Cloud API.

The API key is read from MULTIVOICE_API_KEY when not passed explicitly
and is never logged. Retries with exponential backoff apply to 429 and
5xx responses (honoring Retry-After); streaming is not auto-retried;
resubmit with an Idempotency-Key instead.
"""

import asyncio
import os
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from types import TracebackType
from typing import Self

import httpx

from multivoice.errors import (
    APIConnectionError,
    APITimeoutError,
    MultiVoiceError,
    error_from_problem,
    error_from_response,
    parse_retry_after,
)
from multivoice.models import (
    AudioOptions,
    CloneChallenge,
    CloneCreated,
    Job,
    ModelFamily,
    Problem,
    StreamChunk,
    StreamDone,
    SynthesizeRequest,
    SynthesizeResponse,
    Usage,
    VoiceKind,
    VoiceList,
    VoiceRevoked,
)

DEFAULT_BASE_URL = "https://voice.ebusinessglobe.com/api/v1"
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_BACKOFF_BASE = 0.5
_BACKOFF_CAP = 30.0


def _resolve_api_key(api_key: str | None) -> str:
    key = api_key if api_key is not None else os.environ.get("MULTIVOICE_API_KEY")
    if not key:
        raise MultiVoiceError("API key required: pass api_key= or set MULTIVOICE_API_KEY")
    return key


def _resolve_base_url(base_url: str | None) -> str:
    url = base_url or os.environ.get("MULTIVOICE_API_BASE_URL") or DEFAULT_BASE_URL
    return url.rstrip("/")


def _synthesize_payload(
    text: str,
    voice_id: str | None,
    language: str,
    model: ModelFamily | None,
    audio: AudioOptions | Mapping[str, object] | None,
    speed: float,
    pitch: float,
) -> dict[str, object]:
    options = AudioOptions.model_validate(audio) if audio is not None else None
    request = SynthesizeRequest(
        text=text,
        voice_id=voice_id,
        language=language,
        model=model,
        audio=options,
        speed=speed,
        pitch=pitch,
    )
    return request.model_dump(exclude_none=True, mode="json")


def _idempotency_headers(idempotency_key: str | None) -> dict[str, str]:
    return {"Idempotency-Key": idempotency_key} if idempotency_key is not None else {}


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    header = parse_retry_after(response.headers.get("Retry-After"))
    if header is not None:
        return min(header, _BACKOFF_CAP)
    return min(_BACKOFF_BASE * (1 << attempt), _BACKOFF_CAP)


def _iter_sse_blocks(lines: Iterator[str]) -> Iterator[str]:
    block: list[str] = []
    for line in lines:
        if line == "":
            if block:
                yield "\n".join(block)
                block = []
        else:
            block.append(line)
    if block:
        yield "\n".join(block)


async def _aiter_sse_blocks(lines: AsyncIterator[str]) -> AsyncIterator[str]:
    block: list[str] = []
    async for line in lines:
        if line == "":
            if block:
                yield "\n".join(block)
                block = []
        else:
            block.append(line)
    if block:
        yield "\n".join(block)


def _parse_sse_block(block: str) -> tuple[str, str] | None:
    event = "message"
    data_lines: list[str] = []
    for line in block.splitlines():
        if line.startswith("event:"):
            event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())
    if not data_lines:
        return None
    return event, "\n".join(data_lines)


def _handle_stream_event(event: str, data: str) -> StreamChunk | StreamDone:
    if event == "audio":
        return StreamChunk.model_validate_json(data)
    if event == "done":
        return StreamDone.model_validate_json(data)
    if event == "error":
        raise error_from_problem(Problem.model_validate_json(data))
    raise MultiVoiceError(f"unexpected SSE event {event!r}")


def _voices_params(
    language: str | None, kind: VoiceKind | None, limit: int, cursor: str | None
) -> dict[str, str | int]:
    params: dict[str, str | int] = {"limit": limit}
    if language is not None:
        params["language"] = language
    if kind is not None:
        params["kind"] = kind
    if cursor is not None:
        params["cursor"] = cursor
    return params


def _clone_form(
    name: str,
    challenge_id: str | None,
    sample: bytes | None,
    consent_recording: bytes | None,
) -> tuple[dict[str, str], dict[str, tuple[str, bytes, str]] | None]:
    data = {"name": name}
    if challenge_id is None:
        return data, None
    if sample is None or consent_recording is None:
        raise MultiVoiceError("challenge_id requires both sample and consent_recording")
    data["challenge_id"] = challenge_id
    files = {
        "sample": ("sample.wav", sample, "audio/wav"),
        "consent_recording": ("consent.wav", consent_recording, "audio/wav"),
    }
    return data, files


class Client:
    """Synchronous client of the MultiVoice Cloud REST API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Create a client; the key falls back to MULTIVOICE_API_KEY."""
        self._max_retries = max_retries
        self._client = httpx.Client(
            base_url=_resolve_base_url(base_url),
            timeout=timeout,
            transport=transport,
            headers={"Authorization": f"Bearer {_resolve_api_key(api_key)}"},
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, object] | None = None,
        params: dict[str, str | int] | None = None,
        headers: dict[str, str] | None = None,
        data: dict[str, str] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = self._client.request(
                    method, path, json=json, params=params, headers=headers, data=data, files=files
                )
            except httpx.TimeoutException as exc:
                if attempt >= self._max_retries:
                    raise APITimeoutError(str(exc)) from exc
                delay = min(_BACKOFF_BASE * (1 << attempt), _BACKOFF_CAP)
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise APIConnectionError(str(exc)) from exc
                delay = min(_BACKOFF_BASE * (1 << attempt), _BACKOFF_CAP)
            else:
                if response.status_code in _RETRY_STATUSES and attempt < self._max_retries:
                    delay = _retry_delay(response, attempt)
                elif response.status_code >= 400:
                    raise error_from_response(response)
                else:
                    return response
            time.sleep(delay)
            attempt += 1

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
        idempotency_key: str | None = None,
    ) -> SynthesizeResponse:
        """Synthesize speech synchronously and return the signed audio URL.

        Args:
            text: Input text within the plan's character limit.
            voice_id: Voice to use; omitted takes the plan default.
            language: BCP 47 language tag.
            model: Model family; omitted takes the plan default.
            audio: Requested audio quality (validated against the plan).
            speed: Rate multiplier (0.5-2.0).
            pitch: Semitone offset (-12 to 12).
            idempotency_key: Optional key making retries safe.

        Returns:
            The synthesis result with audio_url and usage.
        """
        payload = _synthesize_payload(text, voice_id, language, model, audio, speed, pitch)
        response = self._request(
            "POST", "/synthesize", json=payload, headers=_idempotency_headers(idempotency_key)
        )
        return SynthesizeResponse.model_validate(response.json())

    def stream(
        self,
        text: str,
        voice_id: str | None = None,
        *,
        language: str = "tg",
        model: ModelFamily | None = None,
        audio: AudioOptions | Mapping[str, object] | None = None,
        speed: float = 1.0,
        pitch: float = 0.0,
        idempotency_key: str | None = None,
    ) -> Iterator[StreamChunk | StreamDone]:
        """Stream synthesis as SSE: audio chunks, then a final done event.

        Args:
            text: Input text within the plan's character limit.
            voice_id: Voice to use; omitted takes the plan default.
            language: BCP 47 language tag.
            model: Model family; omitted takes the plan default.
            audio: Requested audio quality.
            speed: Rate multiplier.
            pitch: Semitone offset.
            idempotency_key: Optional key for safe resubmission.

        Yields:
            StreamChunk items (base64 pcm16) followed by one StreamDone.

        Raises:
            APIError: On HTTP errors or an SSE ``error`` event.
        """
        payload = _synthesize_payload(text, voice_id, language, model, audio, speed, pitch)
        with self._client.stream(
            "POST",
            "/synthesize/stream",
            json=payload,
            headers=_idempotency_headers(idempotency_key),
        ) as response:
            if response.status_code >= 400:
                response.read()
                raise error_from_response(response)
            for block in _iter_sse_blocks(response.iter_lines()):
                parsed = _parse_sse_block(block)
                if parsed is not None:
                    yield _handle_stream_event(*parsed)

    def list_voices(
        self,
        *,
        language: str | None = None,
        kind: VoiceKind | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> VoiceList:
        """List preset voices and your clones, with optional filters."""
        response = self._request(
            "GET", "/voices", params=_voices_params(language, kind, limit, cursor)
        )
        return VoiceList.model_validate(response.json())

    def get_job(self, job_id: str) -> Job:
        """Get synthesis job status by ID."""
        response = self._request("GET", f"/jobs/{job_id}")
        return Job.model_validate(response.json())

    def get_usage(self) -> Usage:
        """Get usage counters and current plan limits."""
        response = self._request("GET", "/usage")
        return Usage.model_validate(response.json())

    def create_clone(
        self,
        name: str,
        *,
        challenge_id: str | None = None,
        sample: bytes | None = None,
        consent_recording: bytes | None = None,
        idempotency_key: str | None = None,
    ) -> CloneChallenge | CloneCreated:
        """Create a voice clone via the two-step consent flow.

        Args:
            name: Display name of the clone.
            challenge_id: From step 1; required to submit recordings.
            sample: Voice reference audio (WAV bytes, 3-15 s).
            consent_recording: The speaker reading the consent phrase.
            idempotency_key: Optional key making retries safe.

        Returns:
            CloneChallenge when only the name is sent (step 1), or
            CloneCreated when recordings are submitted (step 2).
        """
        data, files = _clone_form(name, challenge_id, sample, consent_recording)
        response = self._request(
            "POST",
            "/voices/clones",
            data=data,
            files=files,
            headers=_idempotency_headers(idempotency_key),
        )
        if response.status_code == 202:
            return CloneCreated.model_validate(response.json())
        return CloneChallenge.model_validate(response.json())

    def delete_voice(self, voice_id: str) -> VoiceRevoked:
        """Revoke a clone and its consent; samples are deleted within 30 days."""
        response = self._request("DELETE", f"/voices/{voice_id}")
        return VoiceRevoked.model_validate(response.json())

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> Self:
        """Enter the context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the client on exit."""
        self.close()


class AsyncClient:
    """Asynchronous client of the MultiVoice Cloud REST API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Create a client; the key falls back to MULTIVOICE_API_KEY."""
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(
            base_url=_resolve_base_url(base_url),
            timeout=timeout,
            transport=transport,
            headers={"Authorization": f"Bearer {_resolve_api_key(api_key)}"},
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, object] | None = None,
        params: dict[str, str | int] | None = None,
        headers: dict[str, str] | None = None,
        data: dict[str, str] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = await self._client.request(
                    method, path, json=json, params=params, headers=headers, data=data, files=files
                )
            except httpx.TimeoutException as exc:
                if attempt >= self._max_retries:
                    raise APITimeoutError(str(exc)) from exc
                delay = min(_BACKOFF_BASE * (1 << attempt), _BACKOFF_CAP)
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise APIConnectionError(str(exc)) from exc
                delay = min(_BACKOFF_BASE * (1 << attempt), _BACKOFF_CAP)
            else:
                if response.status_code in _RETRY_STATUSES and attempt < self._max_retries:
                    delay = _retry_delay(response, attempt)
                elif response.status_code >= 400:
                    raise error_from_response(response)
                else:
                    return response
            await asyncio.sleep(delay)
            attempt += 1

    async def synthesize(
        self,
        text: str,
        voice_id: str | None = None,
        *,
        language: str = "tg",
        model: ModelFamily | None = None,
        audio: AudioOptions | Mapping[str, object] | None = None,
        speed: float = 1.0,
        pitch: float = 0.0,
        idempotency_key: str | None = None,
    ) -> SynthesizeResponse:
        """Synthesize speech synchronously (async version of Client.synthesize)."""
        payload = _synthesize_payload(text, voice_id, language, model, audio, speed, pitch)
        response = await self._request(
            "POST", "/synthesize", json=payload, headers=_idempotency_headers(idempotency_key)
        )
        return SynthesizeResponse.model_validate(response.json())

    async def stream(
        self,
        text: str,
        voice_id: str | None = None,
        *,
        language: str = "tg",
        model: ModelFamily | None = None,
        audio: AudioOptions | Mapping[str, object] | None = None,
        speed: float = 1.0,
        pitch: float = 0.0,
        idempotency_key: str | None = None,
    ) -> AsyncIterator[StreamChunk | StreamDone]:
        """Stream synthesis as SSE (async version of Client.stream)."""
        payload = _synthesize_payload(text, voice_id, language, model, audio, speed, pitch)
        async with self._client.stream(
            "POST",
            "/synthesize/stream",
            json=payload,
            headers=_idempotency_headers(idempotency_key),
        ) as response:
            if response.status_code >= 400:
                await response.aread()
                raise error_from_response(response)
            async for block in _aiter_sse_blocks(response.aiter_lines()):
                parsed = _parse_sse_block(block)
                if parsed is not None:
                    yield _handle_stream_event(*parsed)

    async def list_voices(
        self,
        *,
        language: str | None = None,
        kind: VoiceKind | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> VoiceList:
        """List preset voices and your clones (async)."""
        response = await self._request(
            "GET", "/voices", params=_voices_params(language, kind, limit, cursor)
        )
        return VoiceList.model_validate(response.json())

    async def get_job(self, job_id: str) -> Job:
        """Get synthesis job status by ID (async)."""
        response = await self._request("GET", f"/jobs/{job_id}")
        return Job.model_validate(response.json())

    async def get_usage(self) -> Usage:
        """Get usage counters and current plan limits (async)."""
        response = await self._request("GET", "/usage")
        return Usage.model_validate(response.json())

    async def create_clone(
        self,
        name: str,
        *,
        challenge_id: str | None = None,
        sample: bytes | None = None,
        consent_recording: bytes | None = None,
        idempotency_key: str | None = None,
    ) -> CloneChallenge | CloneCreated:
        """Create a voice clone via the consent flow (async)."""
        data, files = _clone_form(name, challenge_id, sample, consent_recording)
        response = await self._request(
            "POST",
            "/voices/clones",
            data=data,
            files=files,
            headers=_idempotency_headers(idempotency_key),
        )
        if response.status_code == 202:
            return CloneCreated.model_validate(response.json())
        return CloneChallenge.model_validate(response.json())

    async def delete_voice(self, voice_id: str) -> VoiceRevoked:
        """Revoke a clone and its consent (async)."""
        response = await self._request("DELETE", f"/voices/{voice_id}")
        return VoiceRevoked.model_validate(response.json())

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        """Enter the async context manager."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the client on exit."""
        await self.aclose()
