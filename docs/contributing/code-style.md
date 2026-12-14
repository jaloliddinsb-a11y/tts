# Code style

Applies to all Python code in `packages/` and `notebooks/`. Enforced
by ruff, mypy, and pre-commit once the packages land in Phase 1;
follow it from the first line of code.

## Python

- **Python 3.12+**. Modern syntax: `X | None`, `list[str]`, `match`
  where it clarifies.
- **ruff** for linting and formatting. Enabled rule families:
  `E`, `F`, `W` (pycodestyle/pyflakes), `I` (import order),
  `UP` (pyupgrade), `B` (bugbear), `SIM` (simplify), `RUF`, `D`
  (pydocstyle, Google convention).
  Line length 100. No `# noqa` without a comment explaining why.
- **mypy --strict** for all packages. Public functions fully typed;
  no bare `Any` without justification; `py.typed` marker in each
  package.
- **Google-style docstrings** on public modules, classes, and
  functions (rendered by mkdocstrings). Args, Returns, Raises where
  applicable. Private helpers: a one-line docstring is enough.
- **Typing over comments**: prefer precise types and small functions
  to explanatory comments. Comment only non-obvious *why*.
- **Error handling**: raise specific exceptions; define package-level
  exception types inheriting from a package base error. Never silence
  exceptions with bare `except:`. Validate at boundaries (user text,
  files, network); trust internal code.
- **Logging**: `logging` with a module-level logger
  (`logging.getLogger(__name__)`). **No `print`** in package code
  (CLI entry points may use a console layer). No f-strings in log
  calls; use lazy `%s` formatting. Never log personal data or voice
  sample contents.
- **Paths**: `pathlib.Path`, not `os.path` string surgery.
- **Determinism**: seed and record RNG state in training code; data
  loader state must be checkpointable (Colab sessions are ≤ 24 h).
- **Checkpoints**: save and load **safetensors only**; never
  `torch.load` untrusted files (see [SECURITY.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/SECURITY.md)).

## Tests

- **pytest**; tests mirror package layout under `tests/`.
- New behavior needs tests in the same PR; bug fixes need a
  regression test that fails before the fix.
- **Coverage target: 85% for `multivoice-text`** (normalization and G2P are
  rule-heavy and must be exhaustively tested — numbers, dates, money,
  units, abbreviations, Roman numerals, loanwords, izofa, stress
  exceptions). Other packages: meaningful coverage of public
  behavior, no fixed number yet.
- Golden tests for the frontend: input text → expected normalized
  text → expected phonemes; stored as data files, easy to extend via
  PR.
- No network or GPU in unit tests; mark slow/GPU tests
  (`@pytest.mark.slow`, `@pytest.mark.gpu`) and keep them out of the
  default CI run.
- Property-based tests (hypothesis) encouraged for normalization
  round-trips.

## Notebooks

- Notebooks in `notebooks/` are **thin**: setup, configuration, and
  orchestration only. All logic lives in the packages and is tested
  there.
- Outputs are stripped with **nbstripout** (pre-commit hook); never
  commit outputs, tokens, or Drive paths with personal identifiers.
- Every notebook runs top-to-bottom on a fresh Colab session and
  resumes with `--resume auto`.

## Commits and branches

- **Conventional Commits** (see [CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md)):
  `feat(text): ...`, `fix(models): ...`, `docs: ...`, `test: ...`,
  `chore(deps): ...`. Scope = package short name (`text`, `models`,
  `server`, `sdk`, `mcp`) or area.
- Branches: `feat/short-topic`, `fix/short-topic`, `docs/short-topic`,
  `lexicon/short-topic`; lowercase, hyphenated.
- DCO sign-off on every commit (`git commit -s`).

## Dependencies

- Managed with **uv**; lockfile committed; no unpinned runtime deps.
- **License allowlist** for new dependencies: Apache-2.0, MIT,
  BSD-2/3-Clause, ISC, PSF, MPL-2.0 (file-level copyleft, review
  required). GPL/AGPL/LGPL, NC, ND, or unlicensed code: rejected for
  anything shipped or used to train released weights. Record every
  model checkpoint's code license, weights license, and data
  provenance in `docs/legal/third-party-models.md` before use.
- Prefer the standard library; a new dependency needs a reason in the
  PR description. Dev-only deps go in the dev group.

## Performance

- **Benchmark before optimizing, and prove the win.** Changes to hot
  paths (G2P, normalization, streaming inference, vocoder) must
  include before/after numbers from the benchmark suite (planned,
  Phase 1) in the PR description.
- Latency targets from the architecture brief are goals, not
  promises; report measured RTF and first-packet latency with
  hardware assumptions.
- No speculative micro-optimizations that hurt readability without
  measured gains.
