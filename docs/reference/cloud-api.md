---
title: Cloud API reference
description: MultiVoice Cloud public REST API v1 - authentication, endpoints, schemas, audio formats, errors, rate limits, and versioning.
---

# Cloud API reference

The public REST API of MultiVoice Cloud. The machine-readable contract
is [openapi.yaml](openapi.yaml); this page and the spec describe the
same API and change together. Usage examples are in
[use the cloud API](../how-to/use-the-cloud-api.md).

!!! note "Available in Phase 1"

    The API launches in Phase 1. This reference is the planned v1
    contract; it freezes at launch.

## Base URL and versioning

```text
https://voice.ebusinessglobe.com/api/v1
```

The version is in the path. Breaking changes ship under a new path
version (`/v2`); additive changes (new optional fields, new endpoints)
may appear within v1. See the deprecation policy below.

## Authentication

Every request carries an API key as a bearer token:

```text
Authorization: Bearer <api-key>
```

Keys are created and revoked in the user cabinet; API access requires
a paid plan. The API **never reads session cookies** — it is
CSRF-safe by construction. CORS is restricted to allowed origins.
Keys are stored hashed server-side; only a prefix is shown after
creation.

## Idempotency

`POST /synthesize` and `POST /voices/clones` accept an
`Idempotency-Key` header (any unique string, for example a UUID).
Repeating a request with the same key returns the original result
instead of creating a duplicate job or clone. Keys are remembered for
24 hours.

## Rate limits

Limits are plan entitlements. Responses carry the IETF
rate-limit header fields (draft-ietf-httpapi-ratelimit-headers):

```text
RateLimit-Policy: "daily";q=5;w=86400
RateLimit: "daily";r=3;t=43200
```

`q` is the quota, `w` the window in seconds, `r` the remaining
allowance, `t` the seconds until reset. Exceeding a limit returns
`429` with a `Retry-After` header and one of the codes
`quota_exceeded`, `concurrency_limit`, or `rate_limited`.

## Pagination

List endpoints accept `limit` (default 20, max 100) and `cursor`
(opaque string from the previous response). Responses carry
`next_cursor`; `null` means the end of the list.

## The audio object

Requests may include an `audio` object; omitted fields take the
plan's defaults. Values are validated against the plan's
`audio_quality` entitlement; out-of-tier requests fail with
`audio_quality_not_allowed` ([quality tiers](../explanation/audio-quality.md)).

| Field | Type | Values | Default |
|---|---|---|---|
| `sample_rate` | integer | 24000, 48000 | plan default (Free 24000, paid 48000) |
| `channels` | integer | 1, 2, 6 | 1 |
| `spatial` | string | `mono`, `stereo`, `binaural`, `surround_5_1` | `mono` |
| `format` | string | `wav`, `flac`, `mp3`, `opus`, `pcm16` | plan default |
| `bit_depth` | integer | 16, 24 | 16 |

`binaural` and `surround_5_1` arrive in Phase 2 (Business). `channels`
must be consistent with `spatial` (mono → 1, stereo/binaural → 2,
surround_5_1 → 6). `bit_depth` applies to `wav`, `flac`, and `pcm16`
(`pcm16` is always 16).

### Audio formats

| `format` | Container / encoding | Content type |
|---|---|---|
| `wav` | RIFF WAVE, PCM | `audio/wav` |
| `flac` | FLAC, lossless | `audio/flac` |
| `mp3` | MPEG layer III | `audio/mpeg` |
| `opus` | Ogg Opus | `audio/ogg; codecs=opus` |
| `pcm16` | raw little-endian signed 16-bit PCM | `audio/L16` |

## POST /synthesize

Synthesize speech synchronously. The response returns when audio is
complete; the audio itself is downloaded from a signed URL.

### Synthesize request

| Field | Type | Required | Notes |
|---|---|---|---|
| `text` | string | yes | within the plan's `max_chars_per_request` |
| `voice_id` | string | yes | preset or your own clone |
| `language` | string | no | BCP 47, default `tg` |
| `model` | string | no | `multivoice-flow` or `multivoice-lm`; default per plan |
| `audio` | object | no | see the audio object above |
| `speed` | number | no | 0.5–2.0, default 1.0 |
| `pitch` | number | no | semitones, −12 to 12, default 0 |

```json
{
  "text": "Салом, ҷаҳон!",
  "language": "tg",
  "voice_id": "voice_123",
  "audio": {"format": "wav", "sample_rate": 48000, "channels": 2, "spatial": "stereo", "bit_depth": 24}
}
```

### Synthesize response

`200 OK`:

```json
{
  "job_id": "job_123",
  "status": "succeeded",
  "audio_url": "https://storage.example/signed-url",
  "audio": {"format": "wav", "sample_rate": 48000, "channels": 2, "spatial": "stereo", "bit_depth": 24},
  "duration_seconds": 1.8,
  "usage": {"characters": 12, "audio_seconds": 1.8}
}
```

`audio_url` is signed and expires per the plan's retention policy.
Errors: `invalid_request`, `unauthorized`, `voice_not_found`,
`text_too_long`, `audio_quality_not_allowed`, `quota_exceeded`,
`concurrency_limit`, `rate_limited`.

## POST /synthesize/stream

Same request body as `POST /synthesize`. Responds with
`text/event-stream` (SSE): audio chunks as they are produced.

### Stream events

| Event | Data fields | Meaning |
|---|---|---|
| `audio` | `seq`, `data` (base64 pcm16), `sample_rate`, `channels` | one audio chunk, in order |
| `done` | `job_id`, `duration_seconds`, `audio_url` | synthesis complete; audio stored |
| `error` | RFC 9457 problem object | synthesis failed mid-stream |

```text
event: audio
data: {"seq":0,"data":"<base64>","sample_rate":24000,"channels":1}

event: done
data: {"job_id":"job_123","duration_seconds":1.8,"audio_url":"https://storage.example/signed-url"}
```

Stream chunks are always pcm16 at the requested sample rate and
channel count; the stored file uses the requested `format`.

## GET /voices

List preset voices and your own clones.

### Voices query parameters

| Parameter | Type | Notes |
|---|---|---|
| `language` | string | filter by supported BCP 47 language |
| `kind` | string | `preset` or `clone` |
| `limit`, `cursor` | | pagination |

### Voices response

`200 OK`:

```json
{
  "voices": [
    {
      "id": "voice_123",
      "name": "Preset voice",
      "kind": "preset",
      "languages": ["tg"],
      "preview_url": "https://storage.example/preview",
      "status": "ready",
      "created_at": "2026-12-14T10:00:00Z"
    }
  ],
  "next_cursor": null
}
```

Clone `status` values: `pending_verification`, `ready`, `rejected`,
`revoked`. Presets are always `ready`.

## POST /voices/clones

Create a voice clone with verified consent
([lifecycle](../explanation/voice-cloning-and-consent.md)).
`multipart/form-data`, two steps on one endpoint.

### Clone challenge request

Send only `name`. The service returns a consent challenge:

`200 OK`:

```json
{
  "challenge_id": "chal_123",
  "consent_phrase": "Ман розӣ ҳастам, ки овози ман истифода шавад.",
  "expires_at": "2026-12-14T12:00:00Z"
}
```

The phrase is randomly generated per challenge; the example
illustrates the format. The speaker must read it within the window.

### Clone creation request

Send all fields:

| Field | Type | Notes |
|---|---|---|
| `challenge_id` | string | from the challenge step |
| `name` | string | display name |
| `sample` | file | voice reference audio (3–15 s; WAV recommended) |
| `consent_recording` | file | the speaker reading the consent phrase |

### Clone creation response

`202 Accepted`:

```json
{"voice_id": "voice_456", "status": "pending_verification"}
```

Verification (liveness, same-speaker match, blocklist, moderation) is
asynchronous; poll `GET /voices/{id}`. Errors: `consent_required`
(missing/expired challenge), `consent_verification_failed` (speaker
mismatch or phrase mismatch), `quota_exceeded` (clone limit),
`invalid_request`.

## GET /voices/{id}

### Voice response

`200 OK`: a single voice object as in the list response. Clones are
visible only to their owner. `404 voice_not_found` otherwise.

## DELETE /voices/{id}

Revoke a clone and its consent. Preset voices cannot be deleted
(`403 forbidden`).

### Revocation response

`202 Accepted`:

```json
{
  "voice_id": "voice_456",
  "status": "revoked",
  "deletion_deadline": "2027-01-13T12:00:00Z"
}
```

The clone becomes unusable immediately; the clone and its samples are
deleted within 30 days (`deletion_deadline`).

## GET /jobs/{id}

### Job response

`200 OK`:

```json
{
  "job_id": "job_123",
  "status": "succeeded",
  "created_at": "2026-12-14T11:59:00Z",
  "duration_seconds": 1.8,
  "audio_url": "https://storage.example/signed-url",
  "problem": null
}
```

`status`: `queued`, `running`, `succeeded`, `failed`. `audio_url` and
`duration_seconds` are present on success; `problem` carries the
failure reason otherwise. `404 job_not_found` for unknown IDs.

## GET /usage

### Usage response

`200 OK`:

```json
{
  "plan": "free",
  "period": {"start": "2026-12-01T00:00:00Z", "end": "2027-01-01T00:00:00Z"},
  "requests": 3,
  "audio_seconds": 42,
  "characters": 300,
  "limits": {
    "requests_per_day": 5,
    "concurrent_streams": 1,
    "max_audio_seconds_per_request": 20,
    "max_chars_per_request": 500,
    "voice_clones_max": 0
  }
}
```

Limits reflect the account's current entitlements; `null` means
unlimited within the published fair-use policy. The values above are
an example Free account, not a contract — entitlements are
operator-configurable.

## Error model

Errors are RFC 9457 problem details (`application/problem+json`):

```json
{
  "type": "urn:multivoice:problem:quota-exceeded",
  "title": "Daily quota exceeded",
  "status": 429,
  "detail": "The daily request quota for this plan is exhausted.",
  "instance": "/api/v1/synthesize",
  "code": "quota_exceeded"
}
```

`code` is the stable machine-readable identifier; `type` is its URN.

| `code` | HTTP | Meaning |
|---|---|---|
| `invalid_request` | 400 | malformed body or parameters |
| `unauthorized` | 401 | missing or invalid API key |
| `forbidden` | 403 | key valid, action not allowed |
| `audio_quality_not_allowed` | 403 | requested audio quality exceeds the plan |
| `consent_required` | 403 | clone without a valid consent challenge |
| `voice_not_found` | 404 | unknown or not visible to this key |
| `job_not_found` | 404 | unknown job |
| `text_too_long` | 422 | text exceeds `max_chars_per_request` |
| `consent_verification_failed` | 422 | liveness or speaker match failed |
| `quota_exceeded` | 429 | plan quota exhausted (daily requests, clones) |
| `concurrency_limit` | 429 | too many concurrent streams |
| `rate_limited` | 429 | fair-use rate limit hit |
| `internal_error` | 500 | server fault; safe to retry with idempotency key |

## Deprecation policy

- Deprecated endpoints and fields keep working for at least 6 months
  after announcement (policy target).
- Deprecated responses carry `Deprecation` and `Sunset` headers
  (RFC 8594); the Sunset date is the removal date.
- Changes are announced in the changelog and the docs before they
  ship.
