---
title: Use the cloud API
description: Synthesize Tajik speech with the MultiVoice Cloud REST API or Python SDK - sync, streaming, voices, cloning, errors.
---

# Use the cloud API

This guide shows how to synthesize speech with MultiVoice Cloud using
curl or the Python SDK. The full endpoint contracts are in the
[cloud API reference](../reference/cloud-api.md) and the
[OpenAPI spec](../reference/openapi.yaml).

!!! note "Available in Phase 1"

    The cloud API and the `multivoice-sdk` package launch in Phase 1.
    All commands and code on this page are planned until then.

## Get an API key

1. Sign in to [MultiVoice Cloud](https://voice.ebusinessglobe.com) and
   open the user cabinet.
2. Create an API key (API access requires a paid plan). The key is
   shown once; store it in a secret manager or environment variable.
3. Export it for the examples below:

```bash
export MULTIVOICE_API_KEY="your-api-key"
```

All requests authenticate with `Authorization: Bearer <key>`. The API
never reads session cookies.

## Synthesize (sync)

```bash
curl -sS https://voice.ebusinessglobe.com/api/v1/synthesize \
  -H "Authorization: Bearer ${MULTIVOICE_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Салом, ҷаҳон!",
    "language": "tg",
    "voice_id": "voice_123",
    "audio": {"format": "wav", "sample_rate": 48000, "channels": 2, "spatial": "stereo"}
  }'
```

The response is JSON with a signed `audio_url`; download the audio
before the URL expires:

```bash
curl -sS -o speech.wav "https://storage.example/signed-url-from-response"
```

The `audio` object is optional; omit it to get your plan's defaults
(see [audio quality](../explanation/audio-quality.md)). Requesting
quality above your plan returns an `audio_quality_not_allowed` error.

## Synthesize (streaming)

`POST /synthesize/stream` takes the same body and returns
Server-Sent Events: base64 audio chunks as they are produced, then a
`done` event.

```bash
curl -N https://voice.ebusinessglobe.com/api/v1/synthesize/stream \
  -H "Authorization: Bearer ${MULTIVOICE_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"text": "Салом, ҷаҳон!", "language": "tg", "voice_id": "voice_123"}'
```

Each `audio` event carries `seq`, base64 `data` (pcm16), `sample_rate`,
and `channels`; play chunks in order. The final `done` event carries
`job_id`, `duration_seconds`, and the stored `audio_url`.

## Python SDK

Planned SDK surface (Phase 1):

```python
import os

from multivoice import Client

client = Client(api_key=os.environ["MULTIVOICE_API_KEY"])

result = client.synthesize(
    text="Салом, ҷаҳон!",
    language="tg",
    voice_id="voice_123",
    audio={"format": "wav", "sample_rate": 48000, "channels": 2, "spatial": "stereo"},
)
result.save("speech.wav")

for chunk in client.synthesize_stream(text="Салом, ҷаҳон!", voice_id="voice_123"):
    play_pcm16(chunk.data, chunk.sample_rate, chunk.channels)
```

`language` is a BCP 47 tag; `tg` is the default. More languages arrive
through [language packs](add-a-language.md).

## List voices

```bash
curl -sS "https://voice.ebusinessglobe.com/api/v1/voices?limit=20" \
  -H "Authorization: Bearer ${MULTIVOICE_API_KEY}"
```

The response lists preset voices and your own clones (`kind`:
`preset` or `clone`), each with supported `languages` and a
`preview_url`. Clones are private to your account.

## Clone a voice (consent flow)

Cloning requires the voice owner's verified consent
([explanation](../explanation/voice-cloning-and-consent.md)). The flow
is two calls to `POST /voices/clones`:

1. **Start the challenge** — send only `name` (multipart). The response
   contains a random `consent_phrase`, a `challenge_id`, and an
   expiry. The speaker must read that exact phrase.
2. **Submit recordings** — send `challenge_id`, `name`, `sample`
   (voice reference audio file), and `consent_recording` (the speaker
   reading the phrase, recorded within the time window). The service
   verifies liveness and same-speaker match; the clone appears with
   status `pending_verification`, then `ready` or `rejected` via
   `GET /voices/{id}`.

```bash
curl -sS https://voice.ebusinessglobe.com/api/v1/voices/clones \
  -H "Authorization: Bearer ${MULTIVOICE_API_KEY}" \
  -F "name=My voice"
```

```bash
curl -sS https://voice.ebusinessglobe.com/api/v1/voices/clones \
  -H "Authorization: Bearer ${MULTIVOICE_API_KEY}" \
  -F "challenge_id=chal_123" \
  -F "name=My voice" \
  -F "sample=@sample.wav" \
  -F "consent_recording=@consent.wav"
```

To revoke consent, `DELETE /voices/{id}`; the clone and its samples
are deleted within 30 days.

## Errors and rate limits

Errors are RFC 9457 `application/problem+json` with a stable `code`:

```json
{
  "type": "urn:multivoice:problem:quota-exceeded",
  "title": "Daily quota exceeded",
  "status": 429,
  "detail": "The daily request quota for this plan is exhausted.",
  "code": "quota_exceeded"
}
```

Handle `quota_exceeded`, `concurrency_limit`, and `rate_limited` with
backoff; `text_too_long` by splitting the text; `audio_quality_not_allowed`
by lowering the `audio` request. Rate-limit state is in the
`RateLimit-Policy` and `RateLimit` response headers, and 429 responses
carry `Retry-After`. The full code table is in the
[reference](../reference/cloud-api.md).

For repeated safe retries, send an `Idempotency-Key` header on
`POST /synthesize` and `POST /voices/clones`.
