# Documentation guide

This is the documentation rule for MultiVoice. It applies to every Markdown
file in the repository. Docs are code: they live next to the code,
change in the same PR, and pass the same review bar.

## Framework: Diátaxis

All documentation belongs to exactly one of the four
[Diátaxis](https://diataxis.fr/) modes. Do not mix modes on one page.

| Mode | Answers | Folder |
|---|---|---|
| Tutorial | "teach me" (learning) | `docs/tutorials/` |
| How-to guide | "help me do X" (task) | `docs/how-to/` |
| Reference | "tell me exactly" (facts) | `docs/reference/` |
| Explanation | "help me understand" (context) | `docs/explanation/` |

Other folders under `docs/`:

- `docs/contributing/` — this guide and the code style guide.
- `docs/adr/` — architecture decision records.
- `docs/data/` — dataset sources and datasheets (planned, Phase 1).
- `docs/legal/` — third-party model provenance (planned, Phase 1).
- `docs/model-cards/` — model cards (planned with the first release).

If a page starts explaining *why* inside a how-to, split it: keep the
steps in the how-to, move the reasoning to an explanation page, link
between them.

## Style

Primary references:

- [Google developer documentation style guide](https://developers.google.com/style)
  — the default for word choice and grammar questions.
- [Microsoft Writing Style Guide](https://learn.microsoft.com/en-us/style-guide/welcome/)
  — secondary reference where Google is silent.

Voice and tone:

- Second person ("you"), active voice, present tense.
- Short sentences; one idea per sentence; no marketing language.
- Be honest about status: mark anything not yet runnable as
  "planned (Phase N)". Never document vaporware as working.
- Inclusive language per the Google guide: "allowlist/denylist",
  "primary/replica", "they" for a person of unknown gender; no
  ableist idioms ("sanity check" → "quick check").
- Tajik examples use correct Tajik Cyrillic (ӣ ӯ ҳ ҷ қ ғ); Russian
  loanwords keep Russian spelling.

## Structure rules (Markdown)

- One H1 per file, first line of the file (after optional front
  matter).
- YAML front matter for docs-site pages: `title`, `description`, and
  `nav_order` or MkDocs `nav` placement as configured.
- Headings: ATX (`#`), sentence case ("Train the vocoder", not "Train
  The Vocoder"), no trailing punctuation, no skipped levels (H2 → H3,
  never H2 → H4).
- Maximum line length is **not enforced** as a prose rule; wrap for
  readability. The CI markdownlint configuration disables MD013.
- Links to repo files are **relative** (`../adr/README.md`), never
  absolute GitHub URLs; external links are full URLs. No dead links —
  do not link to things that do not exist yet; say "planned" instead.
- Every image has meaningful alt text.
- Diagrams are [Mermaid](https://mermaid.js.org/) code blocks, not
  binary images, so they diff and stay editable.
- Code blocks always carry a language tag (`bash`, `python`, `yaml`,
  `text` for trees). Commands must be copy-safe: no shell prompts
  (`$`), no ellipses inside runnable commands, placeholders clearly
  marked in prose.
- Lists and fenced blocks are surrounded by blank lines; files end
  with a single newline. Follow markdownlint defaults otherwise.

## Docs-as-code workflow

- A code change that alters behavior updates the docs **in the same
  PR**. Reviewers reject PRs that defer docs.
- CI checks (landing with the packages in Phase 1):
  - **markdownlint** — structure and formatting;
  - **Vale** — prose style (Google style rules, project vocabulary:
    MultiVoice, multivoice-text, multivoice-flow, multivoice-lm, Tajik, somoni);
  - **lychee** — link checking, including relative links and anchors.
- The docs site is built with **MkDocs Material**; `mkdocs.yml` lands
  in Phase 1. Pages must build without warnings.
- API reference is **generated, not hand-written**:
  - Python: Google-style docstrings rendered by **mkdocstrings**;
  - REST API: generated from the OpenAPI 3.1 schema of MultiVoice Cloud's
    public API (published spec, planned Phase 1). Hand-written pages
    explain *how to use* the API; the generated reference lists it.

## ADRs and RFCs

- Write an **ADR** ([MADR 4.0](../adr/template.md)) when a decision is
  made that is costly to reverse or surprising later: choice of
  model family, phoneme set, vocoder, storage format, license.
  ADRs are immutable records; supersede, don't rewrite. Index:
  [docs/adr/README.md](../adr/README.md).
- Use an **RFC** ([rfcs/README.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/rfcs/README.md)) *before* the
  decision, to propose and debate a substantial change. RFC = proposal
  and discussion; ADR = the decision and its context, written after.
  An accepted architectural RFC is followed by an ADR that references
  it.

## Model cards and datasheets

Required for every release, no exceptions:

- **Model cards** (Mitchell et al., 2019) in `docs/model-cards/` and as the
  README of each Hugging Face Hub model repo: intended use, out-of-
  scope use, training data summary and licenses, evaluation results
  (CER, speaker similarity, MOS), limitations and biases, consent and
  watermarking notes. Hub repos carry HF YAML metadata (`language:
  [tg]`, `pipeline_tag: text-to-speech`, `license: other`,
  `license_name: multivoice-model-license`, `license_link`, tags, datasets,
  `base_model` when fine-tuned), audio samples, and the eval table.
  Weights are safetensors only. Cloning-capable models are gated.
- **Datasheets** (Gebru et al., 2021) in `docs/data/` for every
  dataset used: motivation, composition, collection, consent,
  preprocessing, uses, distribution, maintenance. Every source is
  listed in `docs/data/sources.md` with a license and a status
  (verified / to verify / rejected).

## README rules

The root README stays minimal: badges, one-paragraph pitch, key
features, honest status, architecture diagram, layout, quickstart,
roadmap, responsible use, contributing, license, citation,
translations. Detail goes to `docs/`, not the README. Package READMEs
(planned) follow the same skeleton scoped to the package.

## Changelog and versioning

- [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/):
  every user-visible change gets an entry under `[Unreleased]` in the
  same PR, in the right group (Added / Changed / Deprecated / Removed
  / Fixed / Security).
- [Semantic Versioning](https://semver.org/): breaking public API or
  phoneme-set changes bump the major version; model releases use tags
  `model-vX.Y.Z` and the same version string in the GitHub release,
  CHANGELOG, and the Hub repo.

## Translations

- **English is the source of truth.** Every policy and guide is
  written in English first.
- Russian (`*.ru.md`) and Tajik (`*.tg.md`) translations exist for the
  READMEs and, over time, key guides. Translations lag the English
  text; each translated file links to its English source.
- Translation changes are separate PRs labeled `lang/tajik` (or the
  Russian equivalent in the PR title); Tajik docs require review by a
  native speaker before merge. Corrections from native speakers are
  always welcome.
- Never machine-translate policy text without native review.

## Versioned docs

The docs site is versioned with **mike** (planned with the site in
Phase 1): `main` builds as "dev", each release publishes a version,
"latest" points to the newest stable release. Policy files
(CONTRIBUTING, SECURITY, governance) are not versioned — they always
apply to the current state of the project.

## Review checklist for docs PRs

- [ ] Correct Diátaxis mode; no mixing.
- [ ] One H1, sentence-case headings, blank lines around blocks.
- [ ] Relative links resolve; no links to non-existent artifacts.
- [ ] Code blocks tagged; commands copy-safe; status honest
      ("planned (Phase N)" where applicable).
- [ ] Alt text on images; Mermaid for diagrams.
- [ ] Vale and markdownlint clean (once CI lands: run locally).
- [ ] English source updated first; translations marked or filed as
      follow-up issues with `lang/tajik`.
- [ ] Changelog entry if the docs change reflects a user-visible
      behavior change.
