# MultiVoice RFCs

RFCs (Requests for Comments) are how MultiVoice makes substantial design
decisions in the open.

## When an RFC is needed

Required for changes to:

- model architecture, training approach, or the phoneme set;
- the text frontend's public behavior (normalization rules, SSML
  subset, phoneme inventory);
- the public API of any package, the SDK surface, or MCP tools;
- data or licensing policy;
- anything else with cross-cutting impact or hard-to-reverse
  consequences.

Not needed for: bug fixes, incremental improvements, lexicon entries,
docs, tests, refactors with no behavior change. When unsure, ask in
Discussions → Ideas; a maintainer will say whether an RFC is needed
(`needs-rfc` label).

## Lifecycle

1. **Draft.** Copy [0000-template.md](0000-template.md) to
   `NNNN-short-title.md`. Take the next number from the highest
   existing RFC number plus one (check open PRs to avoid collisions;
   the maintainer resolves conflicts at merge). Open a PR. The RFC is
   written in English.
2. **Discussion.** The PR is the discussion venue. Iterate on the
   text; summarize long threads into the document. Anyone may
   comment; maintainers moderate.
3. **FCP (Final Comment Period).** When a maintainer believes the
   design is settled, they propose FCP with a disposition (accept /
   reject). FCP lasts **10 calendar days** and is announced with the
   `status/fcp` label and a note in the PR title. Blocking concerns
   must be raised during FCP.
4. **Decision.** After FCP, maintainers decide by lazy consensus or
   vote per [GOVERNANCE.md](../GOVERNANCE.md):
   - **Accepted** — the PR is merged; implementation may begin.
     Record the outcome as an ADR if it is an architectural decision.
   - **Rejected** — the PR is closed with a written rationale.
   - **Withdrawn** — the author withdraws; the PR is closed.

An accepted RFC is a design record, not a commitment that the core
team will implement it. Implementation PRs reference the RFC.
Amendments to an accepted RFC go through a new RFC that supersedes it.

## Numbering and status

- Files: `NNNN-short-title.md`, numbers never reused.
- `0000-template.md` is the template, not a real RFC.
- Each RFC carries a status line: Draft / Discussion / FCP / Accepted
  / Rejected / Withdrawn, updated in the document as it progresses.

## Index

No RFCs yet. The list of accepted RFCs will be maintained here as
they are merged.
