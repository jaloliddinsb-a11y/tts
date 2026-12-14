# MultiVoice governance

This document describes how the MultiVoice open-source project is run. It is
inspired by the governance of CNCF and Linux Foundation projects,
scaled to the current size of the project.

## Roles

### Contributor

Anyone who contributes code, lexicon entries, data, docs, translations,
issues, or reviews. No formal status required; follow
[CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).

### Triager

A trusted contributor with GitHub triage permissions: labels,
milestones, closing duplicates, requesting clarifications. Triagers
cannot merge. Nominated by any maintainer, confirmed by lazy consensus
of the maintainers.

### Committer / Maintainer

A contributor with write access who reviews and merges PRs in one or
more ownership areas, cuts releases, and mentors contributors.
Maintainers are expected to:

- respond to review requests within the SLA in
  [CONTRIBUTING.md](CONTRIBUTING.md) (first response ≤ 5 working days);
- uphold the Code of Conduct and the licensing gate;
- keep CI green and docs current in their areas.

### Lead Maintainer

The project founder, currently
[@jaloliddinsb-a11y](MAINTAINERS.md). The lead maintainer sets
direction, resolves deadlocks, owns releases and security response,
and is the final escalation point for conduct issues. The role can be
delegated or transferred by an explicit, documented decision recorded
as an ADR.

## Becoming a maintainer

Maintainership is earned by sustained, high-quality contribution:

1. A track record of merged PRs and helpful reviews in an area
   (typically several months of activity; lexicon, docs, and
   translation work counts equally with code).
2. Nomination by an existing maintainer in a private maintainer
   discussion, with evidence of contributions.
3. Lazy consensus among maintainers over 7 days; any maintainer may
   request a vote instead.
4. On acceptance: added to [MAINTAINERS.md](MAINTAINERS.md) and
   [CODEOWNERS](.github/CODEOWNERS), granted write access.

Inactive maintainers (no activity for 6 months without notice) move to
emeritus status after a private check-in; access is removed, credit
remains. Emeritus maintainers can return through the same nomination
process.

## Decision making

- **Lazy consensus** is the default: a proposal proceeds if no
  maintainer objects within 7 days. Silence is consent.
- **Voting** when lazy consensus fails: one vote per maintainer,
  simple majority, quorum of two thirds of active maintainers. The
  lead maintainer breaks ties.
- **RFC required** for changes to model architecture, the phoneme set,
  training approach, the public API, or governance-adjacent design —
  see [rfcs/README.md](rfcs/README.md).
- **ADRs** record decisions once made — see
  [docs/adr/README.md](docs/adr/README.md).

## Code ownership areas

Ownership is enforced via [CODEOWNERS](.github/CODEOWNERS). Areas:

- **frontend/text** — `packages/multivoice-text`, normalization, G2P,
  lexicon.
- **models** — `packages/multivoice-models`, training recipes, `notebooks/`.
- **server** — `packages/multivoice-server`, inference and streaming.
- **sdk/mcp** — `packages/multivoice-sdk`, `packages/multivoice-mcp`.
- **docs** — `docs/`, READMEs, translations.
- **data/trust & safety** — datasets, consent policy, model license,
  abuse handling (`RESPONSIBLE_AI.md`, `MODEL_LICENSE.md`).

All areas are currently owned by the lead maintainer; new maintainers
take over areas as they join.

## Conflict resolution

1. Try to resolve technical disagreements in the PR or RFC discussion,
   focusing on evidence (benchmarks, eval results, licenses).
2. If unresolved, any maintainer may call a vote (see above).
3. Conduct issues go privately to the lead maintainer via the contact
   listed on their GitHub profile (see [MAINTAINERS.md](MAINTAINERS.md)),
   never to public issues. The lead maintainer may recuse themselves
   in conflicts involving them; the remaining maintainers then decide
   by vote.
4. Decisions and their rationale are recorded in the RFC, ADR, or a
   private conduct log as appropriate.

## Changes to this document

Changes to governance require an RFC and a majority vote of active
maintainers, and are recorded as an ADR.
