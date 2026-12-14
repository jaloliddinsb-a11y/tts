# ADR 0014: Licensing gate for third-party artifacts

- **Status:** accepted
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** SOTA research review
  ([public summary](../explanation/research-basis.md))
- **Informed:** all contributors

## Context and problem statement

[ADR 0005](0005-open-model-closed-service.md) requires every
third-party component to clear a licensing gate, and
[third-party models](../legal/third-party-models.md) tracks code
license, weights license, and data provenance. The
[SOTA research review](../explanation/research-basis.md) shows that
three columns are not enough: permissive
model cards can hide usage or revenue thresholds, hosted-service
exclusions, and derivative or teacher-use clauses that restrict exactly
what MultiVoice does (commercial hosted service, adapted weights,
distillation). The review also fixes a deny-list of artifacts that must
never ship, a list that needs legal counsel, and a strictly internal
role for OmniVoice.

## Decision drivers

- Every restriction that touches our use must be recorded before use,
  not discovered after release.
- The weights license must be read from the **model-card body**, not
  inferred from repository tags, code licenses, or summaries.
- NC/ND artifacts never enter released weights, their training data,
  or distillation targets.
- Some artifacts are useful only as internal references; that role
  must be explicit and enforced.

## Considered options

1. Keep the three-column gate (code, weights, provenance).
2. Extend the gate to six recorded fields, add a deny-list, a
   counsel-needed list, and an internal-reference-only category.
3. Case-by-case maintainer judgment without a fixed checklist.

## Decision outcome

Chosen option: **extended gate with fixed lists**.

For **every** third-party artifact, record before use:

1. **Code license.**
2. **Weights license, read from the model-card body** of the exact
   revision used.
3. **Training-data provenance.**
4. **Usage/revenue thresholds** (for example user-count or revenue
   caps).
5. **Hosted-service exclusions** (terms that forbid offering the model
   as a service).
6. **Derivative/teacher-use clauses** (terms on fine-tunes, distillation,
   and using outputs as training targets).

**Deny-list — never in anything shipped** (weights, training data, or
distillation targets), with the reason and primary source for each:

- **F5-TTS** — [CC-BY-NC-4.0 weights](https://huggingface.co/SWivid/F5-TTS),
  trained on Emilia (CC-BY-NC).
- **E2-TTS** — [CC-BY-NC-4.0 weights](https://huggingface.co/SWivid/E2-TTS),
  trained on Emilia.
- **ZipVoice weights** — CC-BY-NC per the
  [card body](https://huggingface.co/k2-fsa/ZipVoice/raw/main/README.md)
  (the HF tag does not say so). The
  [Apache-2.0 code](https://github.com/k2-fsa/ZipVoice) may be
  reimplemented ([ADR 0010](0010-adapt-permissive-bases.md)); the
  weights may not be used.
- **OmniVoice weights** — CC-BY-NC per the
  [card body](https://huggingface.co/k2-fsa/OmniVoice/raw/main/README.md);
  also bundles the Higgs v2 tokenizer under its own license.
- **MaskGCT** — [CC-BY-NC-4.0 weights](https://huggingface.co/amphion/MaskGCT).
- **Spark-TTS** — [CC-BY-NC-SA-4.0 weights](https://huggingface.co/SparkAudio/Spark-TTS-0.5B).
- **Llasa / X-Codec2** — CC-BY-NC-4.0 weights
  ([Llasa-3B](https://huggingface.co/HKUSTAudio/Llasa-3B),
  [X-Codec2](https://huggingface.co/HKUSTAudio/xcodec2)).
- **MMS-TTS** (all languages) —
  [CC-BY-NC-4.0 weights](https://huggingface.co/facebook/mms-tts-tgk)
  despite MIT fairseq code.
- **XTTS-v2** — [Coqui Public Model License](https://huggingface.co/coqui/XTTS-v2),
  non-commercial.
- **Higgs Audio v3** — Research and Non-Commercial License
  ([repo](https://github.com/boson-ai/higgs-audio)); production or
  hosted use needs a separate commercial license.
- **Fish-Speech / OpenAudio** —
  [Fish Audio Community License v1.0](https://raw.githubusercontent.com/fishaudio/fish-speech/main/LICENSE)
  grants no license for a hosted TTS/voiceover/voice-cloning service
  (MultiVoice Cloud is excluded regardless of revenue); other
  commercial use is capped at USD 500,000 annual revenue, and training
  or distilling other speech models from it is forbidden.
- **VibeVoice** — MIT tag, but the
  [README](https://github.com/microsoft/VibeVoice) limits use to
  research and development.
- **MLAAD** (dataset) —
  [CC-BY-NC-4.0](https://huggingface.co/datasets/mueller91/MLAAD);
  the production detector uses
  [CodecFake+ (MIT)](https://huggingface.co/datasets/CodecFake/CodecFake_Plus_Dataset)
  instead.

Reimplementation from permissively licensed code or papers is a
separate question from using the weights.

**Counsel needed before any use**: IndexTTS-2/2.5
([bilibili Model Use License](https://huggingface.co/IndexTeam/IndexTTS-2/raw/main/LICENSE.txt):
separate license above 100M MAU or RMB 1B revenue; §3.4(c) reportedly
bars improving other AI models with it or its derivatives), the
Higgs v2 tokenizer
([Boson Higgs Audio 2 Community License](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer/raw/main/LICENSE):
separate license above 100,000 annual active users, "Built with Higgs
Materials…" attribution, derived models must be named starting with
"Higgs Audio 2"), the WavLM-SV checkpoint (license unverified), and
NeuCodec provenance (Apache-2.0 grant but
[Emilia listed among training sets](https://huggingface.co/neuphonic/neucodec)).

**OmniVoice (CC-BY-NC) is an internal quality reference only.** It may
be run to compare quality internally; it never enters weights, training
data, or distillation targets.

The live record is [third-party models](../legal/third-party-models.md);
this ADR fixes the fields and lists it must enforce.

### Consequences

- Good: restrictions that matter to a commercial hosted service are
  caught before use, not after release.
- Good: the deny-list and counsel list make review decisions
  consistent and auditable.
- Bad: more fields to fill and re-verify per artifact; model-card
  bodies change between revisions, so the gate re-reads at every use
  and at release.
- Bad: some attractive artifacts are simply unavailable (deny-list) or
  delayed (counsel), which constrains candidate choice.

### Confirmation

A PR introducing a component fills all six fields from primary sources
and pins the revision. The release checklist re-reads every row used by
the released model and checks the deny-list. Counsel-needed items
require a recorded legal opinion before use. OmniVoice use is logged as
internal reference only.

## Pros and cons of the options

### Three-column gate

- Good: simple; already in place.
- Bad: misses thresholds, hosted-service exclusions, and teacher-use
  clauses — the exact terms that restrict our product.

### Extended gate with fixed lists

- Good: complete for our use cases; consistent, auditable decisions.
- Bad: more review work per artifact; lists need maintenance as new
  models appear.

### Case-by-case judgment

- Good: flexible.
- Bad: inconsistent; the same restrictive clause passes one review and
  fails another; no audit trail.

## More information

- [Third-party models](../legal/third-party-models.md) — the live
  gate record.
- [ADR 0005](0005-open-model-closed-service.md) — the licensing split.
- [ADR 0010](0010-adapt-permissive-bases.md) — the pilot bases this
  gate clears.
- [Data sources](../data/sources.md) — the parallel gate for datasets.
- [Research basis](../explanation/research-basis.md) — public summary
  of the SOTA review, including its licensing findings.
- Revisit when a listed artifact's terms change, or when counsel
  resolves a pending item.
