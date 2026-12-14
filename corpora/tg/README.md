# Tajik speech audit and recording scripts

## Datasheet for FLEURS tg_tj

[Google FLEURS](https://huggingface.co/datasets/google/fleurs), Alexis Conneau
et al., [FLEURS, 2022](https://arxiv.org/abs/2205.12446).
The card specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Retain attribution and the license link when sharing these derivatives.
This snapshot uses all three Tajik Parquet shards from the converted branch.
SHA-256 digests in sha256.json identify the exact inputs.

Use for evaluation research only, including the upstream split called train.
Do not train models or clone voices from these files. Speaker releases have
not been independently checked. The Tajik ASR systems in
[ADR 0011](../../docs/adr/0011-tajik-asr-and-evaluation.md) may already
have seen this material. These are read translations, with limited coverage
of spontaneous speech. Speaker independence is unknown.

### Reproduce from the repository root

Run with uv and a fresh cache directory. Allow 6 GB for input and export.

```bash
uv run --script corpora/tg/build.py data/tg-v1 --export
```

Omit `--export` to rebuild only the audit. If upstream changes, recover the
matching files before rebuilding. Never replace the hashes without review.
The script writes manifests beside itself. Peak-normalized float WAVs for accepted
rows go to `data/tg-v1/eval_only/<split>/<uid>.wav` when exporting.
Use an empty export directory to avoid stale files across versions.

### How to read the manifests

Each JSON line corresponds to a source row in order. The uid encodes the
split and zero-based row index. Source ids identify prompts and may repeat.
Text comes from raw_transcription with NFC, zero-width space removal and
whitespace cleanup. We preserve punctuation, digits and spelling.
Both hashes cover little-endian float32 PCM before (source_sha256)
and after (pcm_sha256) multiplying by the float32 gain. Peak target is
−3 dBFS with at most 60 dB of gain. Amplification can also raise noise.
An initial absolute −50 dBFS RMS gate flagged 2,173 recordings, so the
final screen measures variation after scaling. Audio is mono at 16 kHz.

Select only rows where `review == []`. Other rows remain for inspection.
Flags cover missing basic Cyrillic letters, duration outside 1–30 seconds,
inconsistent sample counts, empty or nonfinite signals, standard deviation below −50 dBFS,
and over 0.1% of samples at absolute amplitude 0.999 or higher.
These thresholds are heuristics. The first accepted PCM copy wins.
For identical texts ignoring case, spacing between words and punctuation,
test has priority over validation, then train. Different readings within
one split remain useful. Report counts can include several flags per row.

No listening, alignment, ASR leakage or demographic audit has been performed.
Review a stratified sample with native speakers before reporting results.
Maintain changes through repository PRs with updated checksums and reports.

## Datasheet for recording prompts

prompts.txt contains original AI-generated Tajik Cyrillic drafts created
for MultiVoice under the repository Apache-2.0 terms. No upstream recordings
or speaker identities are included. These cover everyday dialogue, travel,
finance, education and numbers written out. The build checks uniqueness
and exact normalized overlap against all FLEURS rows. The prompts do not
represent dialects systematically. Obtain native editorial review, project
approval and signed speaker consent before recording. Keep consent records
private. Report corrections by line number in a repository issue.
