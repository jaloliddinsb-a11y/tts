# Architecture decision records

ADRs record significant, hard-to-reverse decisions and their context.
Format: [MADR 4.0](https://adr.github.io/madr/). Process: propose
substantial changes via [RFC](https://github.com/jaloliddinsb-a11y/tts/blob/main/rfcs/README.md) first; write the
ADR when the decision is made. ADRs are immutable — supersede an old
ADR with a new one instead of rewriting it.

How to add one:

1. Copy [template.md](template.md) to `NNNN-short-title.md` with the
   next number.
2. Fill it in; status starts as "proposed", becomes "accepted" or
   "rejected" when decided.
3. Add it to the index below in the same PR.

## Index

| ADR | Title |
|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions |
| [0002](0002-hybrid-model-family.md) | Hybrid model family (flow + speech LM) |
| [0003](0003-tajik-frontend-rules-plus-lexicon.md) | Tajik frontend — rules plus lexicon primary |
| [0004](0004-train-on-colab-with-portable-recipes.md) | Train on Colab with portable recipes |
| [0005](0005-open-model-closed-service.md) | Open model, closed service |
| [0006](0006-watermark-all-outputs.md) | Watermark all outputs |
| [0007](0007-consent-required-voice-cloning.md) | Consent required for voice cloning |
| [0008](0008-safetensors-only-checkpoints.md) | safetensors-only checkpoints |
| [0009](0009-publish-weights-on-hugging-face-hub.md) | Publish weights on Hugging Face Hub |
| [0010](0010-adapt-permissive-bases.md) | Adapt permissive bases, not from-scratch training |
| [0011](0011-tajik-asr-and-evaluation.md) | Tajik ASR for cleaning and evaluation |
| [0012](0012-graphemes-first-ipa-override.md) | Graphemes first, IPA as an override layer |
| [0013](0013-private-watermark-detector.md) | Private watermark detector, hosted verification |
| [0014](0014-licensing-gate.md) | Licensing gate for third-party artifacts |
