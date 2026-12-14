# Responsible AI

MultiVoice generates realistic human speech. This document states what the
models are for, what they must not be used for, and the safeguards the
project applies. The binding terms are in the
[MultiVoice Model License](MODEL_LICENSE.md) (draft); this document explains
them.

## Intended uses

- Accessibility: screen readers, reading aids, audiobooks, and voice
  interfaces in Tajik.
- Education: language learning, pronunciation practice, teaching
  materials.
- Content creation: narration, dubbing, announcements, and IVR with
  preset voices or voices whose owners consented.
- Research: Tajik phonetics, normalization, G2P, and speech synthesis.
- Assistive communication for people who cannot speak, with their own
  recorded voice and consent.

## Out-of-scope and prohibited uses

Prohibited by the model license (Attachment A): impersonation or voice
cloning without documented consent; fraud and social engineering;
disinformation presented as real speech of a real person; harassment;
election manipulation; watermark removal; any illegal use. Also
out of scope: safety-critical announcements without human review, and
any deployment that cannot meet the synthetic-speech disclosure duty
where law requires it.

## Voice cloning consent policy

Cloning a real person's voice requires that person's documented,
informed consent. The consent lifecycle (implemented by MultiVoice Cloud
and required of any downstream deployment):

1. **Liveness check.** The speaker reads a randomly generated consent
   phrase within a limited time window; the recording is the consent
   evidence.
2. **Speaker match.** A speaker encoder verifies that the consent
   recording and the voice sample come from the same speaker.
3. **Moderation.** Flagged clones go to a manual moderation queue; a
   public-figure blocklist is maintained by Trust & Safety.
4. **Evidence retention.** Consent evidence (audio, hash, timestamp)
   is stored for the retention period fixed in the policy.
5. **Revocation.** The speaker can revoke consent at any time; the
   clone and its samples are deleted within 30 days.
6. **Incident response.** Misuse reports trigger a documented incident
   response runbook.

For open datasets contributed to this repository: signed release forms
before recording; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Watermarking

Every synthesized output is watermarked with AudioSeal, and the
detector is published. **The watermark is an auxiliary measure, not a
guarantee**: it can be degraded by re-encoding or attacked by
determined adversaries. It supports attribution and abuse
investigation; it does not replace consent, moderation, or disclosure.
Removing watermarks violates the model license.

## Known limitations and biases

- **No trained weights yet (Phase 0).** All quality statements are
  targets until measured; evaluation results will be published with
  each release.
- Tajik stress and loanword handling can be wrong, especially for
  names, Russian code-switching, and rare words; the lexicon is
  community-correctable.
- Models trained mostly on a few professional voices will reflect
  those voices' accent, gender, and style; dialect coverage of Tajik
  is limited and will be documented per release in the model card.
- Zero-shot cloning quality depends on reference audio; noisy or short
  references degrade similarity and can leak reference artifacts.
- Automatic quality metrics (UTMOS/DNSMOS) are informative only;
  release decisions use human evaluation by native Tajik raters.
- The models can produce fluent but incorrect readings of numbers,
  dates, and money; review critical content before publication.

Each released model ships a model card (Mitchell et al., 2019) with
measured limitations, and each dataset a datasheet (Gebru et al.,
2021).

## Reporting misuse

If you find MultiVoice models or outputs used for impersonation, fraud,
disinformation, or harassment:

1. Report via the report channel on
   <https://voice.ebusinessglobe.com> for anything involving MultiVoice
   Cloud.
2. For misuse of openly released weights elsewhere, contact the lead
   maintainer through the contact listed on their GitHub profile
   ([MAINTAINERS.md](MAINTAINERS.md)) with links, samples, and
   timestamps. Do not post harmful samples publicly.
3. Security vulnerabilities (e.g., consent bypass, watermark evasion)
   go through [SECURITY.md](SECURITY.md), not public issues.

We investigate reports, may revoke access and consent-based clones,
and cooperate with affected persons and, where required, authorities.
