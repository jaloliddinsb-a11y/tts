# ADR 0007: Consent required for voice cloning

- **Status:** accepted
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** responsible AI policy review; second-opinion amendment 7
- **Informed:** all contributors

## Context and problem statement

Zero-shot cloning needs only seconds of reference audio, which makes
cloning a real person's voice trivially easy — and trivially abusive
(impersonation, fraud, harassment). A terms-of-service checkbox does
not prove the speaker consented. We must decide whether cloning ships
at all, and if so, what verification is required before a clone exists.

## Decision drivers

- No clone of a real person without that person's documented,
  informed consent.
- Consent must be verifiable (liveness, same speaker), not asserted.
- Consent must be revocable, with real deletion.
- Abuse response needs evidence and a runbook, not improvisation.
- The requirement must travel with openly released weights.

## Considered options

1. No cloning capability.
2. Cloning with a consent checkbox / terms acceptance only.
3. Cloning gated by a verified consent lifecycle.

## Decision outcome

Chosen option: **verified consent lifecycle**. A clone is created only
after: (1) a random, time-limited consent phrase is read aloud
(liveness); (2) the speaker encoder verifies the consent recording
and the voice sample are the same speaker; (3) blocklist and abuse
checks pass, with flagged cases going to manual moderation. Consent
evidence (audio + hash + timestamp) is retained for the policy period;
the speaker can revoke at any time and the clone and samples are
deleted within 30 days. A public-figure blocklist is owned by Trust &
Safety; misuse triggers an incident response runbook. The watermark
is auxiliary, not protection. The model license requires equivalent
controls of downstream deployments. See
[voice cloning and consent](../explanation/voice-cloning-and-consent.md).

### Consequences

- Good: cloning ships with a defensible consent story and audit trail.
- Good: revocation is a real deletion commitment, not a flag flip.
- Bad: friction for legitimate users (two recordings, a time window);
  accepted as the cost of the capability.
- Bad: speaker-match thresholds need calibration; false rejects and
  accepts are possible and monitored.
- Bad: a coerced or colluding speaker can still pass; residual risk is
  addressed by license, disclosure, and incident response.

### Confirmation

Cloning beta launch requires an end-to-end audit of the lifecycle
including revocation deletion (roadmap exit criterion). Consent
verification failures and moderation decisions are logged; security
bypasses go through [SECURITY.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/SECURITY.md).

## Pros and cons of the options

### No cloning

- Good: eliminates the abuse class entirely.
- Bad: removes legitimate high-value uses (assistive communication
  with one's own voice, consented dubbing); pushes users to unguarded
  tools.

### Checkbox consent

- Good: minimal friction.
- Bad: proves nothing about the speaker; indefensible after the first
  impersonation incident.

### Verified consent lifecycle

- Good: liveness + speaker match + evidence + revocation + moderation
  form a defensible, auditable chain.
- Bad: implementation and moderation cost; calibrated thresholds;
  residual coercion risk.

## More information

- [RESPONSIBLE_AI.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/RESPONSIBLE_AI.md)
- [Voice cloning and consent](../explanation/voice-cloning-and-consent.md)
- [ADR 0006](0006-watermark-all-outputs.md) — auxiliary attribution.
- Revisit if speaker-match false-accept rates prove unsafe in the
  beta, or if liveness is defeated by synthesis attacks.
