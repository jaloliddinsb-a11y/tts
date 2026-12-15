# Tajik recording prompt set (tg)

Prompt sentences for recording the MultiVoice pilot voice(s). One TSV file
per category lives in [`prompts/`](prompts/). Each file has the header

```text
id<TAB>text<TAB>category<TAB>source<TAB>license
```

(`<TAB>` stands for a single tab character.)

- `id` — stable prompt id, `tg-<category>-<NNNN>` (zero-padded, sequential
  within the category).
- `text` — one written Tajik sentence, 3–30 written words (`long` 20–30,
  `short` 3–4). Standalone punctuation does not count as a word.
- `category` — one of the categories below.
- `source` — `multivoice-authors` for every row.
- `license` — `CC0-1.0` for every row.

## Provenance and license

Every sentence was written originally by the MultiVoice authors
(`source=multivoice-authors`). Nothing is copied from books, news, websites,
corpora, or other copyrighted sources. The whole set is dedicated to the
public domain under **CC0-1.0** (`license=CC0-1.0`).

## Categories and counts

| Category | File | Sentences | Purpose |
|---|---|---|---|
| general | `prompts/general.tsv` | 1600 | Everyday declarative sentences; broad vocabulary, varied persons and tenses. |
| questions | `prompts/questions.tsv` | 400 | Interrogatives (кӣ, чӣ, куҷо, кай, чаро, чӣ тавр, чанд, кадом, оё, магар), alternative and tag questions. |
| exclamations | `prompts/exclamations.tsv` | 200 | Praise, joy, surprise, warning, wishes, greetings (all end with `!`). |
| numbers | `prompts/numbers.tsv` | 309 | Cardinals, years, decimals, grouped numbers, ordinals, ranges, fractions, percents, units, fictional phone numbers, №. |
| dates_times | `prompts/dates_times.tsv` | 250 | Dates (DMY and ISO), clock times, weekdays, months, seasons, durations. |
| money | `prompts/money.tsv` | 218 | Prices, salaries, change, discounts, budgets; сомонӣ, дирам, доллар, евро, the `$` symbol; decimal amounts. |
| loanwords | `prompts/loanwords.tsv` | 306 | International/Russian loanwords in Tajik Cyrillic; covers ц, щ, ы, ь, э, ю, я, ё, ж. |
| izofa | `prompts/izofa.tsv` | 300 | Izofa chains (-и / -йи), possessive enclitics, plural izofa, -ро / -ву. |
| long | `prompts/long.tsv` | 150 | Extended sentences (20–30 words) with subordinate clauses. |
| short | `prompts/short.tsv` | 150 | Short sentences (3–4 words). |
| **Total** | | **3883** | |

The per-category allocation above was chosen by the authors to balance
everyday coverage with the phonetic/normalization categories; the total
(3883) is within the kit's 3,000–5,000 sentence range.

## Linguistic coverage

The set is written in modern literary Tajik (Cyrillic) with correct
ғ, ӣ, қ, ӯ, ҳ, ҷ. It is designed to maximise phoneme and diphone coverage:

- all vowels, including the stress-hint letters ӣ and ӯ;
- the consonants қ, ғ, ҳ, ҷ, х and the glottal stop ъ;
- Russian-loanword letters ц, щ, ы, ь, э, ю, я, ё, ж (in `loanwords`);
- consonant clusters and word-final consonants;
- izofa -и / -йи and the enclitics -ам, -ат, -аш, -ро, -ву;
- verb forms across persons (ман, ту, вай/ӯ, мо, шумо, онҳо) and tenses
  (present, past, present continuous, perfect, future);
- the number/date/time/money/percent/unit/ordinal/range/fraction/phone
  expansions exercised by the Tajik text frontend.

Content is neutral and everyday: no personal data, no political or
religious controversy, no violence or other sensitive material.

### Personal data and phone numbers

No prompt names a real person, address, e-mail, or account. The phone-number
prompts in `numbers` use only numbers that cannot be assigned: the country
code `+992` followed by `00`, as in `+992 00 123 45 67`. National
significant numbers do not begin with `0` (it is the trunk prefix), so no
subscriber can hold such a number. Keep to this rule when adding phone
prompts; never use a real or plausible-looking number. A reviewer should
also confirm no prompt happens to describe an identifiable person.

## Validation

The TSVs satisfy the rules enforced by
[`scripts/prompt_coverage.py`](../../../scripts/prompt_coverage.py):

- allowed categories and the exact header;
- fields are parsed exactly as written (no stripping), the same way the
  recorder reads them, so any stray leading or trailing space is an error;
- ids match `tg-<category>-<NNNN>` and agree with the row category;
- 3–30 written words per sentence (standalone punctuation is not a word),
  tightened to 20–30 for `long` and 3–4 for `short`;
- `source` is `multivoice-authors` and `license` is `CC0-1.0` (use
  `--generic-provenance` for other prompt sets);
- a non-empty spoken form after normalization;
- only the Tajik alphabet plus Russian loanword letters, digits, and the
  allowed punctuation set;
- unique ids and no duplicate sentences after frontend normalization
  (including number, date, time, and money expansion).

Run the coverage report with:

```bash
uv run python scripts/prompt_coverage.py --prompts data/recording/tg/prompts
```

Add `--targets` to also enforce the kit's minimum sentence count per
category, the 3,000–5,000 total, and the presence of `$` examples in
`money`. The corpus test in `scripts/tests` enforces the same bounds in CI.
[`COVERAGE.md`](COVERAGE.md) is generated by this script; regenerate it with
the command in its header after any change to the prompts.

## Orthography rule worth checking

The final `-ӣ` is written `-и-` before a vowel, the plural `-ҳо`, and the
object marker `-ро`: `мурғобиҳо`, `киштиро`, `самимианд`, `қавианд`, and the
interrogative `киро` (not `кӣро`). A corpus test rejects `ӣ` inside a word.

## Status

**draft — requires native-speaker review before recording.**

A native Tajik speaker must review the sentences for naturalness,
grammar, orthography (especially ӣ/ӯ and the izofa/enclitic stress
behaviour), and the project-convention number readings before any
recording session uses this set.
