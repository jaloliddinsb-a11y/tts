# ADR 0012: Graphemes first, IPA as an override layer

- **Status:** accepted (amends
  [ADR 0003](0003-tajik-frontend-rules-plus-lexicon.md))
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** SOTA research review
  ([public summary](../explanation/research-basis.md))
- **Informed:** all contributors

## Context and problem statement

[ADR 0003](0003-tajik-frontend-rules-plus-lexicon.md) made rules plus a
community lexicon the primary frontend and described a phoneme stream
as the model input. The
[SOTA research review](../explanation/research-basis.md) separates two
things that ADR 0003 bundled: the *frontend's linguistic work*
(normalization, lexicon, loanwords, stress, SSML) and the *model's
input representation*. Tajik Cyrillic is near-phonemic, and the
permissively licensed bases adapted in
[ADR 0010](0010-adapt-permissive-bases.md) consume text, not IPA. A
mandatory grapheme-to-IPA conversion would add a lossy, hard-to-debug
layer between the frontend and the model without a measured benefit.

## Decision drivers

- Tajik orthography is close to one-letter-one-phoneme; normalized
  graphemes already carry most pronunciation information.
- The adapted bases are text-input models; grapheme input preserves
  their pretrained text priors.
- Errors must stay debuggable and fixable by the community without
  retraining (the ADR 0003 driver is unchanged).
- Pronunciation exceptions (names, loanwords) still need an explicit,
  inspectable override path.

## Considered options

1. Mandatory IPA G2P as the model input (the ADR 0003 pipeline read as
   a required phoneme stream).
2. Normalized graphemes/BPE as the primary model input; IPA G2P as an
   optional override layer.
3. Raw text with no frontend work.

## Decision outcome

Chosen option: **graphemes first, IPA as an override**.

- **Primary model input: normalized Tajik Cyrillic graphemes/BPE.**
  Both families consume the normalized grapheme stream (with stress
  and phrase-break marks), not a mandatory phoneme stream.
- **`multivoice-text` keeps its full scope**: normalization, lexicon,
  loanword handling, stress/prosody, and the SSML subset. None of that
  is removed.
- **IPA G2P is an optional override layer for pronunciation**, applied
  where a lexicon entry or an SSML `phoneme` tag forces a reading. It
  is not the mandatory path from text to model.
- The rules-plus-lexicon primary decision of
  [ADR 0003](0003-tajik-frontend-rules-plus-lexicon.md) stands; what
  changes is the representation handed to the acoustic models.

### Consequences

- Good: no lossy mandatory conversion; the model sees the same
  near-phonemic text the bases were pretrained on.
- Good: community fixes stay one-line lexicon PRs; `explain()` still
  shows every reading and override.
- Good: normalization keeps its exhaustive tests and safety role.
- Bad: golden frontend tests change shape (input → normalized
  graphemes → optional overrides); existing phoneme-stream expectations
  must be migrated.
- Bad: pronunciation control now lives in the override layer; its
  coverage and documentation need care so exceptions do not silently
  fall back to default readings.

### Confirmation

Golden frontend tests assert normalized graphemes and, where present,
override readings. Any change to the primary input representation
requires an RFC. The [frontend explanation](../explanation/tajik-text-frontend.md)
and the [pronunciation how-to](../how-to/add-pronunciation.md) describe
the override layer.

## Pros and cons of the options

### Mandatory IPA G2P

- Good: one explicit pronunciation representation; language-neutral
  in principle.
- Bad: a lossy conversion for a near-phonemic orthography; discards the
  text priors of the adapted bases; harder for the community to debug.

### Graphemes first, IPA override

- Good: matches the orthography and the bases; keeps all frontend
  work; exceptions stay explicit and inspectable.
- Bad: two representations to document (graphemes and override IPA);
  test migration.

### Raw text, no frontend

- Good: simplest pipeline.
- Bad: numbers, dates, money, and loanwords read wrong; loses the
  safety-relevant normalization tests and the community contribution
  surface.

## More information

- [ADR 0003](0003-tajik-frontend-rules-plus-lexicon.md) — the frontend
  decision this ADR amends.
- [ADR 0010](0010-adapt-permissive-bases.md) — the text-input bases
  this representation matches.
- [Tajik text frontend](../explanation/tajik-text-frontend.md).
- Revisit if measured pronunciation errors concentrate in cases the
  grapheme path cannot express and the override layer cannot fix.
