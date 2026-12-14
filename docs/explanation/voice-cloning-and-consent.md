---
title: Voice cloning and consent
description: Technical design of zero-shot voice cloning and the consent lifecycle, with a threat model summary for cloning abuse.
---

# Voice cloning and consent

MultiVoice supports zero-shot voice cloning: a short reference recording
conditions the model to speak in a new voice. That capability is
powerful and easy to abuse, so cloning is gated by a consent lifecycle,
not by a checkbox. This page explains the technical design. The policy
is in [RESPONSIBLE_AI.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/RESPONSIBLE_AI.md); the decision record
is [ADR 0007](../adr/0007-consent-required-voice-cloning.md).

!!! note "Status"

    Cloning ships as a beta in Phase 1 on MultiVoice Cloud. The open
    models support voice prompting; downstream deployments of the
    weights are required by the model license to apply equivalent
    consent controls.

## Cloning mechanisms

Both families clone without per-speaker training:

- `multivoice-flow`: in-context speaker prompt — masked audio infilling
  with a 5–15 s reference — plus a global speaker embedding.
- `multivoice-lm`: zero-shot cloning from a 3–15 s reference through
  the speech LM and the flow decoder.

A shared **speaker encoder** (ECAPA/WavLM-based) produces embeddings
used for three jobs: cloning conditioning, speaker-similarity
evaluation, and consent verification (same-speaker checks). **Speaker
verification alone is insufficient for consent**: it is one check in a
chain that also includes a random spoken nonce, live capture,
anti-spoofing, and replay detection, with uncertain cases abstaining
to human review. Published attack results by others show why:
spoofing attacks succeed ≥97.5% against standalone speaker
verification and ≥82% even against combined systems
([SMIA](https://arxiv.org/abs/2509.07677)), and six multi-corpus
deepfake detectors accepted 67.4–99.4% of clones from one unseen
generator ([arXiv 2612.14852](https://arxiv.org/abs/2612.14852)).

Cloned voices are **private to their owner**. Preset voices are a
curated catalog recorded with signed release forms.

## Consent lifecycle

A clone is created only after all automated checks pass; flagged or
uncertain cases go to human moderation.

```mermaid
sequenceDiagram
    participant U as User
    participant S as Service
    participant E as Speaker encoder
    participant M as Moderation
    U->>S: Start clone (name)
    S-->>U: Random spoken nonce + challenge ID (time-limited)
    U->>S: Live capture of sample + consent recording (reads the nonce)
    S->>S: Liveness check (nonce matches, within time window)
    S->>S: Anti-spoofing and replay detection
    S->>E: Embed sample and consent recording
    E-->>S: Same-speaker similarity score
    S->>S: Blocklist and abuse checks
    alt All checks pass
        S-->>U: Clone created (private)
    else Abstain (uncertain checks)
        S->>M: Human review queue
        M-->>U: Approved or rejected
    else Flagged
        S->>M: Manual moderation queue
        M-->>U: Approved or rejected
    end
    S->>S: Store consent evidence (audio + hash + timestamp)
```

Steps:

1. **Live capture with a random spoken nonce.** The service generates
   a random nonce phrase; the speaker reads it aloud in a live capture
   within a limited time window. A random, time-limited spoken nonce
   defeats replay of an old recording.
2. **Anti-spoofing and replay detection.** The capture is checked for
   synthetic or converted speech and for replay of prior recordings.
   Speaker verification alone is insufficient — a spoofed or replayed
   sample can match a speaker embedding. Checks that cannot decide
   **abstain to human review** rather than guessing.
3. **Speaker match.** The speaker encoder verifies that the consent
   recording and the voice sample come from the same speaker. The
   similarity threshold is a calibrated target, fixed from measured
   score distributions before the beta opens — not a guessed constant.
4. **Moderation.** Flagged or abstained clones enter a manual
   moderation queue. A public-figure blocklist, owned by Trust &
   Safety, blocks cloning of public figures outright.
5. **Evidence retention.** Consent evidence — the consent audio, its
   cryptographic hash, and a timestamp — is stored for the retention
   period fixed in the consent policy (the period is finalized before
   the cloning beta launches). Evidence is encrypted and access-logged.
6. **Revocation.** The speaker can revoke consent at any time. On
   revocation, the clone and its samples are deleted within 30 days;
   the revocation event propagates to every store holding the voice.
7. **Incident response.** Misuse reports trigger a documented incident
   response runbook (report button on the service; see
   [RESPONSIBLE_AI.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/RESPONSIBLE_AI.md)).

The watermark (AudioSeal, on every output) is an **attribution aid, not
protection**: AudioSeal itself is public and MIT-licensed, so a
motivated attacker can remove the watermark — a published
training-free attack removes its detection flag at PESQ ≥ 3.6
([arXiv 2608.16566](https://arxiv.org/abs/2608.16566)). The production detector
weights are not published; verification goes through a rate-limited
hosted API and a signed manifest/fingerprint registry
([ADR 0013](../adr/0013-private-watermark-detector.md)). Consent,
moderation, and disclosure remain the primary controls.

## Threat model summary (cloning abuse)

STRIDE-style summary of the main threats and controls:

| Threat | Example | Control |
|---|---|---|
| Spoofing consent | Uploading a synthetic or converted voice reading a leaked phrase | Random spoken nonce per challenge, live capture, anti-spoofing, speaker match; uncertain checks abstain to human review |
| Replay | Reusing an old consent recording | Challenge IDs are single-use and expire; replay detection on the capture |
| Tampering | Swapping the sample after approval | Hashes of sample and consent audio stored with the evidence; re-verification on change |
| Repudiation | "I never consented" | Retained consent evidence (audio + hash + timestamp) for the policy period |
| Information disclosure | Leaking private voice samples | Clones private to owner; encryption at rest; signed, expiring URLs; access audit |
| Denial of service | Mass clone creation to exhaust GPU | Rate limits and per-plan clone quotas |
| Elevation / abuse | Cloning a public figure for fraud | Public-figure blocklist, manual moderation of flagged clones, report button, incident runbook, watermark for attribution |

Residual risks are accepted explicitly: a determined attacker with a
cooperative or coerced speaker can still pass the checks; the license,
disclosure duty, and incident response address misuse after the fact.
Security issues (consent bypass, watermark evasion) go through
[SECURITY.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/SECURITY.md), not public issues.

## Related pages

- [Cloud API reference](../reference/cloud-api.md) — the clone
  endpoints and consent challenge flow.
- [Models](models.md) — how prompting works in each family.
- [Data strategy](data-strategy.md) — consent for training recordings.
