---
title: Audio quality
description: The audio-render pipeline and quality tiers - honest mono synthesis, native-first 48 kHz with BWE fallback, loudness, and spatial rendering.
---

# Audio quality

This page explains how MultiVoice turns a mono speech signal into the
audio quality each plan receives, and why "stereo" here means real
spatial rendering, not duplicated channels. The `audio` request object
is documented in the [cloud API reference](../reference/cloud-api.md)
and the [MCP how-to](../how-to/use-mcp.md).

## Speech is mono — and that is honest

Speech synthesis produces a **mono** signal: one voice, one channel.
Duplicating that channel into two identical channels adds no
information and no perceived quality. MultiVoice does not do that.
Stereo (and beyond) value comes from a post-processing stage,
`audio-render`, that runs in the inference worker after the vocoder.
The open `multivoice-audio` render module (Apache-2.0, planned) gives
the community the same quality as the hosted service.

## The audio-render pipeline

```mermaid
flowchart LR
    voc["Vocoder output<br/>mono"] --> hr["48 kHz path<br/>native preferred, BWE fallback"]
    hr --> loud["Loudness normalization<br/>EBU R128"]
    loud --> peak["True-peak limiting"]
    peak --> spatial["Spatial rendering<br/>stereo / binaural / 5.1"]
    spatial --> encode["Encode<br/>WAV / FLAC / MP3 / Opus"]
    encode --> out["Output audio"]
```

Stages:

1. **48 kHz: native generation/vocoding preferred, BWE as fallback.**
   Paid tiers get 48 kHz from a native 48 kHz path where possible
   ([ADR 0010](../adr/0010-adapt-permissive-bases.md)). Candidates
   under evaluation: [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2)
   (Apache-2.0, 48 kHz output) and
   [BigVGAN-v2 44 kHz](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x)
   (MIT, resampled to 48 kHz). Bandwidth extension (BWE) from the base
   synthesis rate is the fallback, not the default. A **paired
   listening test decides** between the native path and BWE; quality
   is measured (ViSQOL and listening tests), not assumed. BWE
   reconstructs high-frequency content; it does not invent detail that
   the model never produced. The shared vocoder is additionally
   fine-tuned on mels produced by our own acoustic model, so it renders
   the acoustic model's actual output distribution
   ([models](models.md)).
2. **Loudness normalization (EBU R128)**: −16 LUFS for speech, −14 LUFS
   for social-media targets. Consistent loudness across voices and
   requests.
3. **True-peak limiting** to prevent clipping after encoding.
4. **Spatial rendering**:
   - `stereo` — subtle early reflections plus mid/side widening.
     **Mono-compatible**: summing the channels back to mono must not
     cause phase cancellation or audible degradation; this is checked
     in evaluation.
   - `binaural` — HRTF-based rendering for headphones (Phase 2).
   - `surround_5_1` — dialogue on the center channel plus ambience,
     for video production (Phase 2).
5. **Encoding** to the requested format and bit depth.

## Quality tiers

The entitlement `audio_quality` (editable by the service operator)
defines `max_sample_rate`, `channels_allowed`, `bit_depth_max`,
`spatial_modes`, and `formats` per plan. Defaults:

| Plan | Default audio quality |
|---|---|
| Free | 24 kHz mono; MP3 128 kbps or Opus 64 kbps |
| Pro ($20/month equivalent) | 48 kHz **stereo**; WAV/FLAC 24-bit; MP3 320 kbps; Opus 128 kbps |
| Business ($100/month equivalent) | Pro plus `binaural` and `surround_5_1`; HD voices (`multivoice-lm`); lossless default |

Requests ask for quality through the `audio` object
(`sample_rate`, `channels`, `spatial`, `format`, `bit_depth`). The API
and MCP validate it against the caller's entitlements and reject
out-of-tier requests with an `audio_quality_not_allowed` problem
response. Defaults are chosen per plan when `audio` is omitted.

## Evaluation of rendered audio

Rendered output is evaluated beyond the base speech metrics
([evaluation reference](../reference/evaluation.md)):

- 48 kHz quality: ViSQOL plus a paired listening test that decides
  between the native 48 kHz path and the BWE fallback (neither may
  degrade perceived quality versus the base-rate original).
- Mono-compatibility: stereo renders are summed to mono and checked
  for cancellation and level shifts.
- Loudness conformance to the EBU R128 targets.

## Roadmap beyond stereo

- **Phase 2**: `binaural` and `surround_5_1` (Business).
- **Phase 3**: first-order **Ambisonics** (AmbiX, an open format) for
  VR/360 video.
- **Excluded**: Dolby Atmos (proprietary licensing).
- **Not offered**: sample rates above 48 kHz — no audible gain for
  speech, only larger files.

## Related pages

- [Models](models.md) — where the mono signal comes from (base
  synthesis rate is a design default of 24 kHz; it follows the adapted
  base).
- [Cloud API reference](../reference/cloud-api.md) — the `audio` object
  and format tables.
- [Use MCP](../how-to/use-mcp.md) — the same `audio` object in the
  `synthesize` tool.
