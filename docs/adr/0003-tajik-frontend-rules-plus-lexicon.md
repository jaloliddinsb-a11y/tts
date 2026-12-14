# ADR 0003: Tajik frontend — rules plus lexicon primary

- **Status:** accepted — amended by
  [ADR 0012](0012-graphemes-first-ipa-override.md) (normalized graphemes
  are the primary model input; IPA G2P is an optional override layer)
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** architecture brief second-opinion review
- **Informed:** all contributors

## Context and problem statement

The text frontend must normalize Tajik text (numbers, dates, money,
abbreviations) and convert it to phonemes with correct stress. Two
broad approaches exist: end-to-end neural G2P, or linguistic rules
with a pronunciation lexicon. Tajik Cyrillic is near-phonemic, which
changes the trade-off. The frontend is also the project's most
accessible contribution surface for native speakers.

## Decision drivers

- Tajik orthography is close to one-letter-one-phoneme; rules cover
  the regular core cheaply and explainably.
- Errors must be debuggable and fixable by the community without
  retraining (names, loanwords, stress exceptions).
- Normalization correctness (money, dates) is safety-relevant for
  users; it needs exhaustive tests, not learned approximations.
- Low-resource setting: little paired pronunciation data for neural
  G2P.
- Ambiguous Russian-keyboard substitutes must never be fixed blindly.

## Considered options

1. Neural G2P first (e.g. ByT5 fine-tune), rules as fallback.
2. Rules + community lexicon primary; neural G2P optional for OOV.
3. Pure rules, no lexicon and no neural path.

## Decision outcome

Chosen option: **rules + lexicon primary**. The pipeline is NFC →
character normalization (lexicon/LM-gated look-alike fixes) →
tokenization → normalization → loanword detection → rule-based G2P
with lexicon overrides → stress/prosody → phrase breaks. A small
neural G2P (ByT5-small) may be added for OOV words **only if it shows
measured gains**; it is never a dependency of the core. Normalization
is its own sub-project with exhaustive tests and a code owner. See
[frontend explanation](../explanation/tajik-text-frontend.md).

### Consequences

- Good: every reading is explainable (`explain()`), and a wrong name
  is fixed by a one-line lexicon PR.
- Good: native speakers contribute without ML expertise.
- Bad: rules and exception lists need native review and maintenance;
  linguistic uncertainty is marked explicitly in docs.
- Bad: OOV handling is weaker until (unless) the neural path earns
  its place.

### Confirmation

Golden frontend tests (input → normalized → phonemes) run on every
PR; coverage target 85% for `multivoice-text`. Any neural G2P addition
requires an RFC with before/after eval numbers.

## Pros and cons of the options

### Neural G2P first

- Good: handles OOV and irregular forms without manual entries.
- Bad: opaque errors, retraining to fix a name, scarce Tajik training
  pairs, and no exhaustive-test story for normalization.

### Rules plus lexicon, neural optional

- Good: explainable, community-fixable, testable; matches the
  near-phonemic orthography; neural added only on evidence.
- Bad: lexicon curation effort; exception lists need native review.

### Pure rules

- Good: simplest possible system.
- Bad: names and loanwords have no correction path; community
  contributions have nowhere to land.

## More information

- [Tajik text frontend](../explanation/tajik-text-frontend.md)
- [Add a pronunciation](../how-to/add-pronunciation.md)
- Revisit if OOV error rates dominate CER after the lexicon matures.
