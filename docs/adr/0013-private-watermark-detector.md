# ADR 0013: Private watermark detector, hosted verification

- **Status:** accepted (supersedes the published-detector part of
  [ADR 0006](0006-watermark-all-outputs.md); watermarking every output
  stays)
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** SOTA research review
  ([public summary](../explanation/research-basis.md)); responsible AI
  policy review
- **Informed:** all contributors

## Context and problem statement

[ADR 0006](0006-watermark-all-outputs.md) made AudioSeal watermarking
mandatory on every output and published the detector with each release.
The [SOTA research review](../explanation/research-basis.md) keeps the
watermark but changes the detector distribution: publishing the exact
production detector lets an attacker tune removal attacks against the
very model that judges them — AudioSeal's own authors conclude the
detector weights should stay private
([paper §6](https://arxiv.org/html/2401.17264v1)). At the same time,
honesty requires stating that AudioSeal itself is public and
MIT-licensed — a motivated attacker can obtain or train a detector
regardless of what we publish. Published by others: a training-free
attack removes AudioSeal's detection flag at PESQ ≥ 3.6
([arXiv 2608.16566](https://arxiv.org/abs/2608.16566), single-author,
indicative pending replication), and no surveyed watermark survives
DAC re-synthesis ([RAW-Bench](https://arxiv.org/html/2505.19663v2)).
The watermark is an attribution aid, not protection.

## Decision drivers

- Attribution and abuse investigation must keep working across all
  deployment paths.
- Verification must have an authoritative, rate-limited channel.
- Do not hand attackers the exact production detector to tune removal
  against.
- Honesty: the watermark is removable by a motivated attacker and must
  never be documented or marketed as protection.
- Provenance: outputs should be linkable to a release through signed
  metadata, independent of the watermark.

## Considered options

1. Published detector with each release (the ADR 0006 plan).
2. No detector and no verification path.
3. Private production detector; verification through a rate-limited
   hosted API plus a signed manifest/fingerprint registry.

## Decision outcome

Chosen option: **private production detector with hosted verification**.

- **AudioSeal stays on every output** — cloud, local server, SDK, demo
  Space — exactly as [ADR 0006](0006-watermark-all-outputs.md) decided.
- **The production detector weights are not published.**
- **Verification goes through a rate-limited hosted API**, plus a
  **signed manifest/fingerprint registry** that links released artifacts
  to their provenance.
- **Honest limits, stated plainly**: AudioSeal is itself public and
  [MIT-licensed](https://huggingface.co/facebook/audioseal). Anyone can
  obtain or train a detector, and a motivated attacker can remove the
  watermark. The watermark is an **attribution aid, not protection**;
  consent, moderation, and disclosure remain the primary controls.

### Consequences

- Good: casual removal and detector-tuning attacks get harder; the
  authoritative verification path stays under project control.
- Good: signed manifests give a provenance channel that survives even
  when the watermark is removed.
- Bad: the community cannot run the exact production detector locally
  (a real cost versus ADR 0006); the hosted API must be available,
  rate-limited, and abuse-resistant.
- Bad: signing-key management and registry operations are new
  responsibilities.
- Bad: none of this stops a determined attacker; the docs say so.

### Confirmation

Release gate unchanged: watermark detectable on 100% of sampled
outputs, checked with the production detector. The release checklist
verifies the detector weights are absent from public artifacts and the
manifest registry entry is signed. Docs review checks that no page
describes the watermark as protection.

## Pros and cons of the options

### Published detector (ADR 0006)

- Good: anyone can verify locally; maximal transparency.
- Bad: attackers tune removal against the exact production detector;
  the transparency buys little because AudioSeal is already public.

### No detector, no verification

- Good: no ops burden.
- Bad: attribution becomes unverifiable; contradicts the responsible
  AI policy.

### Private detector, hosted verification

- Good: authoritative verification; higher attacker cost; signed
  provenance independent of the watermark.
- Bad: hosted dependency; rate limits and key management; local
  verification of the exact production detector is no longer possible.

## More information

- [ADR 0006](0006-watermark-all-outputs.md) — the watermarking decision
  this ADR partially supersedes.
- [AudioSeal](https://huggingface.co/facebook/audioseal) — public,
  MIT-licensed; the honesty caveat follows from this.
- [Voice cloning and consent](../explanation/voice-cloning-and-consent.md).
- [Research basis](../explanation/research-basis.md) — public summary
  of the SOTA review, including the watermark-robustness evidence.
- [Evaluation reference](../reference/evaluation.md) — detectability
  gate.
- Revisit if a materially more robust permissive watermark appears, or
  if the hosted verification path proves unusable for legitimate
  research.
