---
title: Use MCP
description: Connect MCP clients to MultiVoice - local stdio server (multivoice-mcp) and the remote cloud endpoint, with tool schemas.
---

# Use MCP

MultiVoice exposes speech synthesis to MCP (Model Context Protocol)
clients two ways:

- **Local MCP server** (`multivoice-mcp`, stdio, Phase 1): runs on your
  machine and talks to the MultiVoice Cloud API. It is an API client,
  not a local inference wrapper.
- **Remote MCP endpoint** (`https://voice.ebusinessglobe.com/mcp`,
  Phase 2): Streamable HTTP transport, OAuth 2.1 per the MCP
  authorization spec, with API-key fallback.

!!! note "Available in Phase 1 / Phase 2"

    The local server ships in Phase 1, the remote endpoint in Phase 2.
    Configurations below are planned until then.

## Local server: Claude Desktop

Add to `claude_desktop_config.json` (Settings → Developer → Edit
Config):

```json
{
  "mcpServers": {
    "multivoice": {
      "command": "uvx",
      "args": ["multivoice-mcp"],
      "env": {
        "MULTIVOICE_API_KEY": "your-api-key"
      }
    }
  }
}
```

## Local server: Claude Code

```bash
claude mcp add multivoice --env MULTIVOICE_API_KEY=your-api-key -- uvx multivoice-mcp
```

## Local server: other MCP clients

Any stdio-capable client works with the same command:

```text
command: uvx
args:    multivoice-mcp
env:     MULTIVOICE_API_KEY=<your key>
```

Environment variables:

| Variable | Meaning |
|---|---|
| `MULTIVOICE_API_KEY` | required; API key from the user cabinet |
| `MULTIVOICE_API_BASE_URL` | optional; defaults to `https://voice.ebusinessglobe.com/api/v1` |

## Remote endpoint (Phase 2)

Clients that support Streamable HTTP with OAuth connect directly:

```json
{
  "mcpServers": {
    "multivoice": {
      "url": "https://voice.ebusinessglobe.com/mcp"
    }
  }
}
```

The client performs the OAuth 2.1 authorization flow against the
service; an API key can be supplied instead where the client supports
bearer headers. The remote endpoint enforces the same plan limits as
the REST API.

## Tools

All tools accept `language` as a BCP 47 tag (default `tg`). The
`audio` object matches the REST API
([reference](../reference/cloud-api.md)): `sample_rate`, `channels`,
`spatial`, `format`, `bit_depth`, validated against your plan's
`audio_quality` entitlement.

### synthesize

Synthesize speech; returns audio content plus a job reference.

Input:

```json
{
  "text": "Салом, ҷаҳон!",
  "language": "tg",
  "voice_id": "voice_123",
  "model": "multivoice-flow",
  "audio": {"format": "wav", "sample_rate": 48000, "channels": 2, "spatial": "stereo"},
  "speed": 1.0,
  "pitch": 0
}
```

Only `text` is required. `model` defaults to the plan's default family;
`speed` is a rate multiplier (default 1.0), `pitch` a semitone offset
(default 0).

Output:

```json
{
  "job_id": "job_123",
  "status": "succeeded",
  "audio": {"data": "<base64>", "format": "wav", "sample_rate": 48000, "channels": 2},
  "duration_seconds": 1.8,
  "audio_url": "https://storage.example/signed-url"
}
```

### list_voices

Input:

```json
{"language": "tg", "kind": "preset"}
```

Both fields optional; `kind` is `preset` or `clone`. Output:

```json
{
  "voices": [
    {
      "id": "voice_123",
      "name": "Preset voice",
      "kind": "preset",
      "languages": ["tg"],
      "preview_url": "https://storage.example/preview",
      "status": "ready"
    }
  ]
}
```

### clone_voice

Two-step consent flow, mirroring `POST /voices/clones`. Without
recordings, it returns a consent challenge:

```json
{"name": "My voice"}
```

```json
{
  "challenge_id": "chal_123",
  "consent_phrase": "Ман розӣ ҳастам, ки овози ман истифода шавад.",
  "expires_at": "2026-12-14T12:00:00Z"
}
```

The phrase above illustrates the format; the service generates a
random phrase per challenge. With recordings (base64 WAV), it creates
the clone:

```json
{
  "name": "My voice",
  "challenge_id": "chal_123",
  "sample": "<base64>",
  "consent_recording": "<base64>"
}
```

```json
{"voice_id": "voice_456", "status": "pending_verification"}
```

Cloning requires verified consent; see
[voice cloning and consent](../explanation/voice-cloning-and-consent.md).

### get_job

Input:

```json
{"job_id": "job_123"}
```

Output:

```json
{
  "job_id": "job_123",
  "status": "succeeded",
  "created_at": "2026-12-14T11:59:00Z",
  "duration_seconds": 1.8,
  "audio_url": "https://storage.example/signed-url"
}
```

`status` is `queued`, `running`, `succeeded`, or `failed`; failed jobs
include a `problem` object.

### get_usage

Input:

```json
{}
```

Output:

```json
{
  "plan": "pro",
  "period": {"start": "2026-12-01T00:00:00Z", "end": "2027-01-01T00:00:00Z"},
  "requests": 120,
  "audio_seconds": 5400,
  "characters": 90000,
  "limits": {"requests_per_day": null, "concurrent_streams": 1}
}
```

`null` limits mean unlimited within the published fair-use policy.

## Errors

Tool errors carry the same problem codes as the REST API
(`quota_exceeded`, `concurrency_limit`, `text_too_long`,
`audio_quality_not_allowed`, …); see the
[error model](../reference/cloud-api.md).
