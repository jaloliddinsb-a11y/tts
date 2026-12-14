# ADR 0001: Record architecture decisions

- **Status:** accepted
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** none (foundational decision at project start)
- **Informed:** all contributors

## Context and problem statement

MultiVoice makes decisions that are costly to reverse and surprising later:
model families, the phoneme set, the vocoder, checkpoint formats,
licensing. Without a record, contributors re-litigate settled
questions and cannot tell why the code looks the way it does. We need
a lightweight, in-repo way to capture decisions and their context.

## Decision drivers

- Decisions must be discoverable next to the code, versioned with it.
- Low overhead: writing one must take minutes, not hours.
- A format recognized outside the project, so outside contributors
  know it already.
- Works with the RFC process (proposal before, record after).

## Considered options

1. No formal record; rely on issues and commit messages.
2. A wiki or external document store.
3. Architecture decision records in `docs/adr/`, MADR 4.0 format.

## Decision outcome

Chosen option: **ADRs in `docs/adr/` using MADR 4.0**, because they
are versioned with the code, reviewable in PRs, and MADR is a widely
used template that keeps records short. Issues and wikis are not
reviewed with the code and drift from it.

### Consequences

- Good: every significant decision has a durable, linkable rationale;
  new contributors get context without asking.
- Good: superseding is explicit, so history is never rewritten.
- Bad: one more artifact to maintain; mitigated by the short template
  and by requiring ADRs only for significant decisions.

### Confirmation

Docs PR review checks that significant architectural changes carry an
ADR (or link an existing one) and that the index in
[README.md](README.md) lists it.

## Pros and cons of the options

### No formal record

- Good: zero overhead now.
- Bad: rationale is lost; decisions get re-argued; onboarding suffers.

### Wiki or external store

- Good: easy editing, no PR friction.
- Bad: not versioned with code, no review, drifts and rots.

### ADRs with MADR 4.0

- Good: in-repo, reviewed, immutable, well-known format.
- Bad: requires discipline to write and index them.

## More information

- MADR: <https://adr.github.io/madr/>
- RFC process: [rfcs/README.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/rfcs/README.md)
- Documentation guide:
  [documentation-guide.md](../contributing/documentation-guide.md)
