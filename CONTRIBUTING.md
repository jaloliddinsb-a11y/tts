# Contributing to MultiVoice

Thank you for helping build open Tajik text-to-speech. This guide
explains how to contribute so your work can be accepted quickly and
with confidence. All participants must follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Code** — the text frontend (`multivoice-text`), models, server, SDK, and
  MCP server.
- **Tajik pronunciation lexicon** — corrections and additions to the
  pronunciation dictionary; this is one of the highest-impact,
  lowest-barrier contributions. Use the
  [pronunciation error form](.github/ISSUE_TEMPLATE/pronunciation_error.yml)
  or edit the lexicon directly.
- **Test sentences** — Tajik sentences covering numbers, dates, money,
  loanwords, izofa, and names for the evaluation set.
- **Data** — speech corpora and text, only with verified licenses and
  speaker consent (see below).
- **Docs** — fixes, tutorials, how-to guides, reference pages.
- **Translations** — Russian and Tajik docs; native Tajik speakers are
  especially welcome (`lang/tajik` label).
- **Recordings** — volunteer voice recordings for open datasets.
  Recording requires a signed release form **before** recording, and
  the consent terms must allow the intended release license. Never
  submit recordings of other people without their documented consent.

## First steps

1. Read the [README](README.md) and the
   [architecture docs](docs/) to understand the project layout.
2. Look for issues labeled
   [good first issue](https://github.com/jaloliddinsb-a11y/tts/labels/good%20first%20issue)
   or
   [help wanted](https://github.com/jaloliddinsb-a11y/tts/labels/help%20wanted).
3. Comment on the issue to claim it before starting larger work, so
   two people don't do the same thing.
4. For anything that changes models, architecture, or the public API,
   start with an [RFC](rfcs/README.md) instead of a pull request.

## Development environment

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Git.

Planned setup (packages arrive in Phase 1):

```bash
git clone https://github.com/<your-fork>/tts.git
cd tts
uv sync
uv run pre-commit install
uv run pytest
```

Tooling (enforced in CI once packages land):

- **ruff** — linting and formatting (`uv run ruff check .`,
  `uv run ruff format .`).
- **mypy** — strict type checking for packages.
- **pytest** — tests; new code needs tests.
- **pre-commit** — runs the above plus markdownlint and YAML checks on
  every commit.

See [docs/contributing/code-style.md](docs/contributing/code-style.md)
for the full style rules.

## Branching and commits

- Fork the repo and create a feature branch from `main`. We use
  trunk-based development: `main` is always releasable; short-lived
  branches, small PRs.
- Branch naming: `feat/short-topic`, `fix/short-topic`,
  `docs/short-topic`, `lexicon/short-topic`.
- **Conventional Commits** are required. Examples:

  ```text
  feat(text): normalize somoni amounts with diram fractions
  fix(models): correct overlap-add seam in chunked streaming
  docs(readme): clarify Phase 0 status
  lexicon(text): add stress for Муро+дова
  test(text): cover Roman numerals in dates
  ```

- **DCO sign-off** is required on every commit: use `git commit -s`,
  which appends `Signed-off-by: Your Name <your@email>`. We use the
  [Developer Certificate of Origin](https://developercertificate.org/)
  instead of a CLA: it is a lightweight per-commit affirmation that
  you have the right to submit the work, with no paperwork, no legal
  entity assignment, and nothing to sign up for. The DCO check blocks
  PRs with unsigned commits.

## Pull requests

Keep PRs small: **prefer fewer than 400 changed lines**. Split large
work into a series of reviewable PRs; open an RFC or issue first to
agree on the split.

PR checklist (also in the PR template):

- [ ] Linked issue (or explanation why none is needed).
- [ ] Tests added or updated; all tests pass locally.
- [ ] Docs updated in the same PR (docs-as-code).
- [ ] `CHANGELOG.md` updated under `[Unreleased]` for user-visible
      changes.
- [ ] All commits signed off (DCO).
- [ ] No secrets, credentials, or personal data in the diff.
- [ ] Licenses of any added data, weights, or vendored code stated in
      the PR and compatible with the allowlist below.
- [ ] RFC linked if the change needs one.
- [ ] Audio samples attached for model changes (before/after).
- [ ] Substantial AI-generated content disclosed (see below).

### Review process and SLA

- A maintainer responds to new PRs and issues within **5 working
  days** (first response: triage, questions, or review — not
  necessarily a merge).
- At least one maintainer approval is required; changes to code you
  own per [CODEOWNERS](.github/CODEOWNERS) need that owner's review.
- Required checks before merge: lint (ruff), types (mypy), tests
  (pytest), DCO, markdownlint, link check, and — for model releases —
  the eval gate. Checks are added to CI as packages land in Phase 1.
- Address review comments with new commits (do not force-push during
  review unless asked); the maintainer squashes on merge.
- If a PR stalls for more than 5 working days after your update, ping
  the reviewer politely or ask in Discussions.

## RFCs

Changes to model architecture, training approach, the phoneme set, the
public API, or other cross-cutting design go through the
[RFC process](rfcs/README.md): Draft → Discussion → Final Comment
Period (10 days) → Accepted/Rejected/Withdrawn. Small fixes and
incremental improvements do not need an RFC.

## Data and model contributions

License allowlist for anything used to train or ship released weights:

- **Allowed:** CC0, CC-BY 4.0, Apache-2.0, MIT, BSD, and similar
  permissive licenses.
- **CC-BY-SA 4.0:** allowed with a note — copyleft may impose
  share-alike obligations on derivatives; a maintainer must assess
  compatibility before acceptance.
- **Never:** NonCommercial (NC) or NoDerivatives (ND) licenses for
  training data of released weights; weights with unclear provenance.

Rules:

- Every dataset needs a datasheet and a verified license recorded in
  `docs/data/sources.md` (planned, Phase 1) before use.
- **Consent is required for any voice**: signed release forms for
  studio and volunteer recordings; the consent lifecycle (liveness
  phrase, speaker match, revocation) is summarized in
  [RESPONSIBLE_AI.md](RESPONSIBLE_AI.md).
- Checkpoints follow the licensing gate: code license, weights
  license, and training-data provenance must be recorded in
  `docs/legal/third-party-models.md` (planned, Phase 1) before any use.
- Use the
  [data contribution form](.github/ISSUE_TEMPLATE/data_contribution.yml)
  to propose a dataset.

## Security issues

Do **not** open public issues for vulnerabilities. Follow
[SECURITY.md](SECURITY.md) (GitHub Private Vulnerability Reporting).

## AI-assisted contributions

AI-assisted contributions are allowed. You are responsible for every
line you submit: you must understand it, test it, and be able to
explain it in review. Disclose substantial AI generation in the PR
description (the template has a field). Do not submit AI-generated
code or data whose license or provenance you cannot verify, and never
paste secrets or personal data into external AI tools. Low-effort,
unreviewed AI output will be closed.

## Recognition

We recognize all kinds of contributions (code, lexicon, data, docs,
translations, reviews, bug reports) in the all-contributors style:
maintainers add contributors to the recognition list in the docs when
a contribution lands. If you were missed, open a docs issue — it will
be fixed.

## Getting help

- Questions and ideas:
  [GitHub Discussions](https://github.com/jaloliddinsb-a11y/tts/discussions)
  (see [SUPPORT.md](SUPPORT.md)).
- Bugs and concrete tasks: GitHub Issues via the issue forms.
- Governance and roles: [GOVERNANCE.md](GOVERNANCE.md) and
  [MAINTAINERS.md](MAINTAINERS.md).
