# ADR 0005: Open model, closed service

- **Status:** accepted
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** owner decision
- **Informed:** all contributors

## Context and problem statement

MultiVoice has two products: open models and tooling that anyone can
use, study, and improve, and a hosted service (MultiVoice Cloud) that
funds the work. We must decide what is open, under which licenses, and
where the boundary sits — including how use-based restrictions travel
with the weights.

## Decision drivers

- Mission: Tajik and other under-served languages benefit most from
  open weights and community contributions.
- Sustainability: the hosted service needs a defensible business.
- Safety: cloning-capable weights must carry enforceable use
  restrictions (consent, no fraud, disclosure).
- License hygiene: code and weights have different license needs;
  third-party components keep their own licenses.

## Considered options

1. Fully open (code, weights, and service).
2. Fully closed (proprietary models and service).
3. Open core: Apache-2.0 code + use-restricted weights in the public
   repo; the cloud service private and proprietary.

## Decision outcome

Chosen option: **open core**. The public repo
(`jaloliddinsb-a11y/tts`) holds the Tajik frontend, both model
families, training recipes, server, SDK, local MCP client, eval suite,
and model cards: code Apache-2.0, weights under the **MultiVoice Model
License** (OpenRAIL-M-style use restrictions: no impersonation without
consent, no fraud, synthetic-speech disclosure; draft pending legal
review). The private repo holds MultiVoice Cloud (web app, billing,
admin, infra) — proprietary. The public docs describe the cloud only
as a hosted service with a public API and MCP endpoint, never its
internals. Third-party provenance is gated in
[third-party models](../legal/third-party-models.md).

### Consequences

- Good: community can use and improve the models commercially within
  the use restrictions; the service funds continued work.
- Good: restrictions pass on to derivatives via the license.
- Bad: two repos and a documentation boundary to maintain; public
  docs must never leak service internals.
- Bad: the weights license needs legal finalization before the first
  release (tracked in the roadmap).

### Confirmation

Docs review enforces the boundary (no cloud internals in the public
repo). Release checklist verifies the license is out of draft and
every component row is verified before weights ship.

## Pros and cons of the options

### Fully open

- Good: maximal community trust and reuse.
- Bad: no defensible service business; use restrictions on weights
  still needed, so "fully open" is partly illusory for cloning models.

### Fully closed

- Good: simplest business protection.
- Bad: contradicts the mission; under-served-language communities lose
  access; no community lexicon/data flywheel.

### Open core with use-restricted weights

- Good: mission and sustainability both served; restrictions travel
  with derivatives; clear repo boundary.
- Bad: license drafting and enforcement effort; boundary discipline.

## More information

- [MODEL_LICENSE.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md) (draft)
- [Third-party models](../legal/third-party-models.md)
- [ADR 0007](0007-consent-required-voice-cloning.md) — the consent
  requirement the license enforces.
- Revisit if the license proves unenforceable in practice or the
  service boundary blocks needed contributions.
