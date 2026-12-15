---
title: Record a pilot voice
description: Record the Tajik pilot voice with multivoice-recorder - consent, prompt-set validation, coverage report, the recording loop, QC thresholds, and session files.
---

# Record a pilot voice

This guide walks one speaker through recording the Tajik pilot set with
`multivoice-recorder`: validate the prompts, check coverage, record in
resumable sessions, and hand the takes to the cleaning pipeline. The
pilot is the adaptation data for both model families
([ADR 0010](../adr/0010-adapt-permissive-bases.md)); why it comes before
the full studio set is in [data strategy](../explanation/data-strategy.md).

!!! note "Status"

    The recorder and the coverage script work today. The prompt TSVs
    under `data/recording/tg/prompts` are being prepared and are not in
    the repository yet, and no pilot audio has been recorded or
    published. Commands below use that directory as the target location.

## Before you record

### Sign the release form

Every voice needs a signed release form **before** recording, and the
consent terms must allow the intended release license. Use the
[speaker release template](../legal/speaker-release-template.md) and have
it reviewed by a qualified lawyer. Store the signed form with the session
directory; it is the consent evidence for the datasheet.

### Prepare the room and the chain

These are standard-practice recommendations for professional speech
recording, not requirements enforced by the software:

- A quiet, acoustically treated room; turn off fans, phones, and anything
  that hums.
- One microphone, one interface, one gain setting for the whole pilot.
  Write the models into `--mic` and `--interface` and the room into
  `--room` so every take carries them.
- A pop filter, a fixed mic distance (about 15–25 cm is a common starting
  point), and headphones for playback.
- Set gain so the loudest reading peaks inside the −12…−6 dBFS window
  (see [Quality control](#quality-control)). Leave headroom; do not
  normalize or limit while capturing.

### Install the capture extra

Live capture needs `sounddevice` and PortAudio; QC and session handling
do not.

```bash
uv sync --all-packages --extra capture
```

### Plan short blocks

A pilot of 10–20 hours (the estimate in
[data strategy](../explanation/data-strategy.md)) spans several days.
Blocks of about two hours with breaks are a common recommendation for
keeping a voice consistent; stop when the speaker tires. Sessions resume,
so you can stop at any point.

## Validate the prompt set

`scripts/prompt_coverage.py` is the strict validator. Run it before every
recording session; the recorder itself only reads rows and does not
validate them.

```bash
uv run python scripts/prompt_coverage.py
```

The default prompt directory is `data/recording/tg/prompts`; pass
`--prompts PATH` to use another. Every `*.tsv` file in the directory is
read. The contract:

- The first line of each file is exactly the header
  `id<TAB>text<TAB>category<TAB>source<TAB>license`, where `<TAB>` is one
  literal tab character (U+0009).
- `id` matches `tg-<category>-<NNNN>` (four digits) and its category part
  equals the row's `category`.
- `category` is one of: `general`, `questions`, `exclamations`,
  `numbers`, `dates_times`, `money`, `loanwords`, `izofa`, `long`,
  `short`.
- `text` is 3–30 words (whitespace-split written form) and uses only the
  letters the Tajik frontend maps to phonemes — the Tajik alphabet plus
  the Russian loanword letters, upper- and lowercase — digits, and the
  punctuation set `.,!?;:—–-()«»"'…%№$€/`.
- `source` and `license` are non-empty; `license` is an SPDX identifier
  such as `CC0-1.0`.
- No duplicate ids, and no two rows whose spoken form is identical after
  frontend normalization (so `25 сомонӣ` and `бисту панҷ сомонӣ` cannot
  both appear).

Validation errors go to stderr and the script exits with code 1. Fix
every error before recording; a non-empty error list means the set must
not be used.

## Check coverage and pick a subset

The same script reports what the set covers, using the phoneme inventory
from the `tg` language pack (never a redeclared alphabet):

```bash
uv run python scripts/prompt_coverage.py --format json
```

The report (Markdown by default, JSON with `--format json`) contains:

- Sentence and normalized-word totals, and the share of questions and
  exclamations (counted from the written text's final `?` or `!`).
- Per-category sentence and word counts.
- Phoneme inventory coverage, with per-phoneme counts and the phonemes
  never seen.
- Diphone coverage within words and across word boundaries, against the
  full inventory cross product; the 20 rarest observed diphones and the
  full list of missing ones.
- Stressed-vowel coverage: how often each vowel phoneme carries stress,
  and which are never stressed.
- A sentence-length histogram over normalized words (buckets 1-4, 5-8,
  9-12, 13-16, 17-20, 21-25, 26-30, 31+).

Use the gaps to commission more prompts before recording, not after.

To pick a short subset for a first chain test, `--select N` greedily
chooses up to N prompts that add the most unseen diphones (ties break by
prompt id; selection stops early once no prompt adds anything new):

```bash
uv run python scripts/prompt_coverage.py --select 50
uv run python scripts/prompt_coverage.py --select 50 --select-out selected.txt
```

Without `--select-out` the script prints only the selected ids, one per
line. With `--select-out` it writes the ids to that file **and** prints
the coverage report including the selection. Record a subset by pointing
`--prompts` at a directory that holds only those rows.

## Start a session

```bash
uv run multivoice-record \
  --prompts data/recording/tg/prompts \
  --session-dir recordings/spk1/s01 \
  --speaker spk1 --session s01 \
  --mic "large-diaphragm condenser" --interface "USB interface" \
  --room "treated booth" --prompt-set-version draft
```

Options, exactly as implemented:

| Option | Required | Default | Meaning |
|---|---|---|---|
| `--prompts` | no | `data/recording/tg/prompts` | directory of per-category prompt TSV files |
| `--session-dir` | yes | — | session directory; created if missing |
| `--speaker` | yes | — | speaker label used in take filenames |
| `--session` | yes | — | session label used in take filenames |
| `--mic` | no | empty | microphone model, stored in the manifest and every sidecar |
| `--interface` | no | empty | audio interface model |
| `--room` | no | empty | recording room description |
| `--date` | no | today (UTC) | session date, ISO 8601 (`YYYY-MM-DD`) |
| `--prompt-set-version` | no | `draft` | version tag of the prompt set being recorded |

Keep `--speaker` and `--session` short and filesystem-safe: they become
part of every filename. Use the same speaker label across sessions and a
new session label per sitting (`s01`, `s02`, …). The speaker label should
match the one on the signed release form.

The recorder reads prompts in filename order, then line order, and
captures 48 kHz / 24-bit / mono PCM. If the directory holds no usable
rows it prints `no prompts found in <path>` and exits with code 1.

## Record each prompt

For every prompt the loop prints its position, id, category, and text:

```text
[1/50] tg-general-0001 (general)
Ман имрӯз ба бозор меравам.
Нажмите Enter, чтобы начать запись.
Press Enter to start recording.
```

Press Enter to start, read the sentence, and press Enter to stop.
Messages are bilingual: Russian first, then English. QC runs immediately
on the take and prints a summary plus one line per check (see
[Quality control](#quality-control)). Then choose an action:

| Key | Action |
|---|---|
| `a` | accept — keep the take and move to the next prompt |
| `r` | re-take — record the same prompt again (take number increments) |
| `s` | skip — leave the prompt unrecorded and move on |
| `p` | play back — listen to the take, then return to the menu |
| `q` | quit — end the session; progress is saved |

An unknown key prints a message and re-shows the menu.

Accept only takes you would keep in a released dataset. Re-take on any
`fail`, and on `warn` unless you have a specific reason to keep the take.
Skipping is fine: a skipped prompt stays unrecorded and can be picked up
in a later session.

## Quality control

`multivoice_recorder.qc.analyze` is pure numpy and runs on every take.
Each check returns `pass`, `warn`, or `fail`; the take's status is the
worst of its checks. The defaults below are **recommendations for
professional speech recording, not physical limits** — they live in
`QCThresholds` in
`packages/multivoice-recorder/src/multivoice_recorder/qc.py` and can be
overridden programmatically.

| Check | Default threshold | Result |
|---|---|---|
| `format` | 48000 Hz / 24-bit / 1 channel | any mismatch fails |
| `clipping` | any sample at or above −0.1 dBFS | any clipped sample fails |
| `peak` | recommended window −12…−6 dBFS | outside the window warns; at or above −1 dBFS fails |
| `level` | RMS at or above −35 dBFS | quieter RMS fails |
| `snr` | at least 20 dB | below warns |
| `dc_offset` | absolute mean sample at most 0.01 | above warns |
| `leading_silence` | at most 1.0 s | longer warns |
| `trailing_silence` | at most 1.5 s | longer warns |

Levels are dBFS relative to full scale; digital silence is reported as
−200 dBFS so reports stay finite. The noise floor is the 10th percentile
of 20 ms frame RMS values (leading and trailing silence and inter-word
pauses); SNR is overall RMS minus that floor. Frames at or below
−45 dBFS RMS count as silence for the leading and trailing measurements.

The full report — peak, RMS, noise floor, SNR, clipping count and ratio,
silence lengths, DC offset, and every check with its detail string — is
written into the take's JSON sidecar.

## Resume or finish a session

Accepted takes are recorded in `progress.json` inside the session
directory. Re-running the same command skips every accepted prompt
(`already accepted, skipping`) and continues with the rest, so a session
can span several days. Re-takes never overwrite: the take number is one
past the highest existing take for that prompt.

`q` quits cleanly and saves progress. To finish, check that the accepted
count matches what you intended to record; skipped prompts are listed by
absence from `progress.json`.

## Check the session output

A session directory holds:

```text
recordings/spk1/s01/
  session.json
  progress.json
  spk1_s01_tg-general-0001_take01.wav
  spk1_s01_tg-general-0001_take01.json
  spk1_s01_tg-general-0002_take01.wav
  spk1_s01_tg-general-0002_take01.json
```

- `session.json` — the manifest: speaker and session ids, mic,
  interface, room, date, prompt-set version, and the format
  (`sample_rate` 48000, `bit_depth` 24, `channels` 1).
- `progress.json` — `{"accepted": {"<prompt-id>": "<take filename>"}}`.
- Takes — `<speaker>_<session>_<prompt-id>_take<NN>.wav`, 48 kHz /
  24-bit / mono PCM, take numbers zero-padded from `01`.
- Sidecars — one `.json` per WAV with `prompt_id`, `prompt_text`,
  `category`, `take`, `started_at` and `finished_at` (UTC, ISO 8601),
  `sample_rate`, `bit_depth`, `channels`, `device` (mic and interface),
  and the `qc` report.

Before handing the set over:

1. Listen to a sample of accepted takes on headphones, including the
   first and last of each sitting.
2. Confirm every accepted take has a WAV and a sidecar, and that the
   sidecar's `prompt_text` matches what was read.
3. Keep the signed release form with the session, and record the set in
   [data sources](../data/sources.md) with a
   [datasheet](../data/datasheet-template.md).
4. Pass the takes to the cleaning pipeline
   ([data strategy](../explanation/data-strategy.md)); quality filters
   there are informative, not a substitute for clean capture.

## Troubleshooting

- **`sounddevice/PortAudio unavailable; install multivoice-recorder[capture]`**
  — the capture extra is missing or PortAudio is not installed on the
  machine. Re-run `uv sync --all-packages --extra capture`; on Linux
  install the PortAudio system package first.
- **`no prompts found in <path>`** — the directory has no `*.tsv` rows.
  Check `--prompts` and run the coverage script.
- **Every take fails `format`** — the capture device is not delivering
  48 kHz / 24-bit / mono. Fix the device settings before recording more.
- **Clipping or hot peaks on every take** — lower the interface gain; do
  not fix it by normalizing afterwards.
- **Low SNR warnings** — reduce room noise first; a quieter room beats
  any post-processing.

## Related pages

- [Speaker release template](../legal/speaker-release-template.md) — the
  consent form required before recording.
- [Data strategy](../explanation/data-strategy.md) — why the pilot comes
  first and how takes are cleaned.
- [Audio quality](../explanation/audio-quality.md) — the 48 kHz path and
  loudness targets downstream of recording.
- [Tajik text frontend](../explanation/tajik-text-frontend.md) — the
  normalization and phoneme inventory the coverage report uses.
- `packages/multivoice-recorder/README.md` — package-level install and
  module overview.
