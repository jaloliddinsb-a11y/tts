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

!!! warning "Native-speaker review comes first"

    The prompt set in `data/recording/tg/prompts` is a **draft**. Do not
    book a studio, pay a speaker, or record a single take until a native
    Tajik speaker has reviewed every category for naturalness, grammar,
    orthography (especially the `ӣ` / `ӯ` spellings and the izofa
    enclitics), loanword choices, and the spoken readings of numbers,
    dates, money, and phone numbers. Fix the rows, regenerate
    [`COVERAGE.md`](https://github.com/jaloliddinsb-a11y/tts/blob/main/data/recording/tg/COVERAGE.md),
    change the status in the prompt-set README from draft, and use the
    reviewed version label in `--prompt-set-version`. Recording a draft
    wastes the speaker's time and the budget.

!!! note "Status"

    The recorder, the coverage script, and the draft prompt TSVs work
    today. No pilot audio has been recorded or published.

## Before you record

### Check who may record

Only adults with legal capacity may record. Confirm this on the release
form; do not make exceptions. Every speaker signs the
[speaker release template](../legal/speaker-release-template.md), reviewed
by a qualified lawyer, **before** the first take, and the consent terms
must allow the intended release license.

### Keep recordings and consent out of the public repository

This repository is public. Raw audio and signed consent forms are personal
data and must never be committed, attached to issues or pull requests, or
pasted into discussions.

- **Record outside the public checkout.** Pass a `--session-dir` on an
  encrypted drive or a private location (for example
  `~/multivoice-recordings/spk01`), not a folder inside a clone of this
  repository.
- `.gitignore` ignores `/recordings/` and everything under
  `data/recording/` except the prompt `*.tsv` and `*.md` files. That is a
  safety net against accidents, not a storage plan.
- **Store signed forms separately**, in a restricted-access location owned
  by the project's legal custodian. They never live next to the takes.
- **Use a private consent id.** Give each speaker a pseudonymous label such
  as `spk01` for `--speaker`. A restricted register maps that label to the
  signed form and the person; the session directory, filenames, sidecars,
  and handoff package carry only the label, never a name, contact detail,
  or identity-document number.

### Prepare the room and the chain

These are standard-practice recommendations for professional speech
recording, not requirements enforced by the software. Write the models and
the room into `--mic`, `--interface`, and `--room` so the session records
them.

Chain:

- A large-diaphragm condenser or a broadcast dynamic microphone, one
  microphone and one interface for the whole pilot.
- An interface with clean preamps, set to 48 kHz and 24-bit, one mono
  channel. Record flat: no compression, EQ, normalization, or limiting
  while capturing.
- A pop filter, a fixed mic distance (about 15–25 cm is a common starting
  point), and the microphone slightly off the axis of the mouth (above or
  beside it, angled toward it) so plosive and breath bursts do not hit the
  capsule head-on. Mark the stand position on the floor and the table so
  you can restore it after a break.
- Closed-back headphones for monitoring and playback, so the click and the
  voice do not bleed into the microphone.

Room:

- A quiet, acoustically treated room or booth. Switch off fans, phones,
  and anything that hums, and close the door and windows.
- Reverberation: aim for a short decay, commonly an RT60 of about
  0.2–0.4 s in the speech band for a small vocal booth. Measure it with a
  clap or a measurement app and write the number in your session notes.
- Background noise: aim for a room noise level around 30 dBA or lower, and
  a recorded noise floor around −60 dBFS or lower at your recording gain.
  The recorder warns below 20 dB SNR (see
  [Quality control](#quality-control)); the noise floor of a quiet booth
  should be well inside that. Record 10 seconds of room tone at the start
  of every sitting and keep it with the notes.

Levels:

- Set gain so the loudest reading peaks inside the −12…−6 dBFS window.
  Leave headroom; never clip.

### Prepare the speaker

- Hydration: water at room temperature within reach, sipped between
  prompts. Silence the phone, and agree a signal for pauses.
- Warm-up: five to ten minutes of reading aloud, humming, or lip trills
  before the first take, then a short test recording at the real distance.
- Breaks: stop for 5–10 minutes at least every 45–60 minutes, and end the
  sitting when the voice tires. A hoarse or strained voice does not match
  earlier takes.
- Consistency: the same time of day when possible, the same energy and
  reading pace across sittings, and the same distance from the microphone.
  Read as in a calm, clear announcement, not a performance.
- Daily target: about 300–500 prompts per day. At that rate the full set
  takes roughly 8–13 recording days, so plan the calendar before booking.

### Install the capture extra

Live capture needs `sounddevice` and PortAudio; QC and session handling
do not.

```bash
uv sync --all-packages --extra capture
```

### Plan sittings and daily allocation

A pilot of 10–20 hours (the estimate in
[data strategy](../explanation/data-strategy.md)) spans several days. Use
**one session directory per speaker** for the whole pilot, with the same
`--speaker` and `--session` labels at every sitting. The recorder reads the
progress stored in that directory and continues with the first prompt that
has not been accepted, so each day the speaker picks up where the previous
sitting stopped. Do not create a new directory per sitting: acceptance is
tracked per directory, and a new directory would start again from the first
prompt.

The date, microphone, interface, and room can change between sittings; the
speaker, the session label, and the prompt-set version must not. A
directory started with a different speaker or prompt set is rejected, which
protects against mixing voices in one folder.

## Validate the prompt set

`scripts/prompt_coverage.py` is the strict validator. Run it before every
recording session and after every edit to the prompts.

```bash
uv run python scripts/prompt_coverage.py --targets
```

`--targets` also enforces the kit's minimum sentence count per category,
the 3,000–5,000 total, and `$` examples in `money`.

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
- Fields are used exactly as written between tabs, with no stripping, the
  same way the recorder reads them. A stray space around an id or text is
  an error, so a validated id is the same progress key and filename part
  when you record.
- `text` is 3–30 written words (standalone punctuation such as `—` or `...`
  is not a word), tightened to 20–30 for `long` and 3–4 for `short`. It
  uses only the letters the Tajik frontend maps to phonemes — the Tajik
  alphabet plus the Russian loanword letters, upper- and lowercase —
  digits, ordinary spaces, and the punctuation set
  `.,!?;:—–-()«»"'…%№$€/+`. The `+` is for phone numbers such as
  `+992 00 123 45 67`. The text must also have a non-empty spoken form
  after normalization.
- `source` is `multivoice-authors` and `license` is `CC0-1.0` for this
  repository's set. For another prompt set, pass `--generic-provenance` to
  accept any non-empty source and SPDX-style license.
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
  --session-dir ~/multivoice-recordings/spk01 \
  --speaker spk01 --session main \
  --mic "large-diaphragm condenser" --interface "USB interface" \
  --room "treated booth" --prompt-set-version reviewed-1
```

Run the same command at every sitting; the recorder continues from the
first prompt that is not yet accepted. Use `--prompt-set-version draft`
only for chain tests. Do not point `--session-dir` inside a clone of this
repository (see [Keep recordings and consent out of the public
repository](#keep-recordings-and-consent-out-of-the-public-repository)).

Options, exactly as implemented:

| Option | Required | Default | Meaning |
|---|---|---|---|
| `--prompts` | no | `data/recording/tg/prompts` | directory of per-category prompt TSV files |
| `--session-dir` | yes | — | session directory; created if missing |
| `--speaker` | yes | — | private speaker label (consent id) used in take filenames |
| `--session` | yes | — | session label used in take filenames; keep it for the whole pilot |
| `--mic` | no | empty | microphone model, recorded for each take |
| `--interface` | no | empty | audio interface model, recorded for each take |
| `--room` | no | empty | recording room description, recorded for each take |
| `--date` | no | today (UTC) | date of the first sitting, ISO 8601 (`YYYY-MM-DD`) |
| `--prompt-set-version` | no | `draft` | version tag of the prompt set being recorded |
| `--device` | no | system default | input device index or name |
| `--list-devices` | no | — | list the input devices and exit |
| `--export-accepted DEST` | no | — | copy accepted takes only to `DEST` and exit |
| `--min-leading-silence S`, `--min-trailing-silence S` | no | recorder default | minimum silence margins in seconds around the speech |

Keep `--speaker` and `--session` short and filesystem-safe: they become
part of every filename, and the recorder rejects labels with path
separators or other unsafe characters. The speaker label is the private
consent id from the restricted register, not a name. If you do not pass
`--device`, the system default input is used; run `--list-devices` first
and pick the audio interface explicitly.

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
| `s` | skip — do not accept this take, leave the prompt open, and move on |
| `p` | play back — listen to the take, then return to the menu |
| `q` | quit — end the session; progress is saved |

An unknown key prints a message and re-shows the menu.

Accept only takes you would keep in a released dataset. Re-take on any
`fail`, and on `warn` unless you have a specific reason to keep the take.

Every take is written to disk (WAV and sidecar) the moment you stop
recording, **including takes you re-take, skip, or abandon with `q`**. Only
accepted takes count: a skipped prompt stays open, has no entry in
`progress.json`, and is offered again at the next sitting. The rejected
files remain in the session directory for audit but are not part of the
dataset, so deliver the accepted takes only (see
[Hand over the recordings](#hand-over-the-recordings)).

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
| `leading_silence` | at least 0.05 s, at most 1.0 s | shorter fails (the onset may be cut off); longer warns |
| `trailing_silence` | at least 0.10 s, at most 1.5 s | shorter fails (the ending may be cut off); longer warns |

Leave a moment of room tone before you speak and after you finish; a take
with no margin fails because the utterance may be truncated. The margins
can be changed with `--min-leading-silence` and `--min-trailing-silence`.

Levels are dBFS relative to full scale; digital silence is reported as
−200 dBFS so reports stay finite. Frames at or below −45 dBFS RMS count as
silence. The noise floor comes from those quiet edge frames when there are
enough of them; otherwise from the quietest frames inside the take, but
only if they are clearly quieter than the take as a whole. When neither
gives real evidence, the report says the noise estimate is insufficient and
does not invent an SNR. The final partial frame is analysed with its real
duration. A take containing NaN or infinite samples, or no samples at all,
is rejected before analysis.

The `format` check verifies the WAV the recorder wrote (sample rate,
channels, and 24-bit PCM subtype). A 24-bit file does not prove that the
interface delivered 24-bit audio: PortAudio does not report the native bit
depth, and the sidecar records it as unknown. Confirm the interface's
sample rate and bit depth in its control panel and note them in the session
notes.

The full report — peak, RMS, noise floor, SNR, clipping count and ratio,
silence lengths, DC offset, and every check with its detail string — is
written into the take's JSON sidecar.

## Resume or finish a session

Accepted takes are recorded in `progress.json` inside the session
directory. Re-running the same command, with the same `--speaker`,
`--session`, and prompt set, skips every accepted prompt
(`already accepted, skipping`) and continues with the first prompt that is
not accepted, so a session can span many days. The recorder checks the
manifest before writing anything and refuses a directory that belongs to a
different speaker, session label, or prompt-set version. Re-takes never
overwrite: the take number is one past the highest existing take for that
prompt.

The manifest also stores a fingerprint of the prompt set. **Freeze the
prompts before the first sitting:** changing any prompt id or text
afterwards makes the recorder refuse to resume, and a resume also
re-checks that every accepted take still has its WAV and sidecar and that
the sidecar text matches the current prompt. Fix or restore the files
instead of overriding the check. Only one recorder can use a directory at
a time.

`q` quits cleanly and saves progress. At the end of each sitting, note how
many prompts are accepted, which are open, and why, in your session notes.

## Check the session output

A session directory holds:

```text
spk01/
  session.json
  progress.json
  spk01_main_tg-general-0001_take01.wav
  spk01_main_tg-general-0001_take01.json
  spk01_main_tg-general-0002_take01.wav
  spk01_main_tg-general-0002_take01.json
```

- `session.json` — the manifest: speaker and session ids, mic,
  interface, room, date of the first sitting, prompt-set version, and the
  format (`sample_rate` 48000, `bit_depth` 24, `channels` 1).
- `progress.json` — `{"accepted": {"<prompt-id>": "<take filename>"}}`.
- Takes — `<speaker>_<session>_<prompt-id>_take<NN>.wav`, 48 kHz /
  24-bit / mono PCM, take numbers zero-padded from `01`.
- Sidecars — one `.json` per WAV with `prompt_id`, `prompt_text`,
  `category`, `take`, `started_at` and `finished_at` (UTC, ISO 8601),
  `sample_rate`, `bit_depth`, `channels`, `device` (mic, interface, and
  room for that take), and the `qc` report.

Keep a short plain-text notes file next to the session directory (not
inside it): the room-tone recording, the measured RT60 and noise floor,
the gain setting, the microphone distance and angle, and any incident.

## Hand over the recordings

Before handing the set over:

1. Listen to a sample of accepted takes on headphones, including the
   first and last of each sitting.
2. Confirm every accepted take has a WAV and a sidecar, and that the
   sidecar's `prompt_text` matches what was read.
3. Export the accepted takes only:

   ```bash
   uv run multivoice-record --session-dir ~/multivoice-recordings/spk01 \
     --export-accepted ~/multivoice-handoff/spk01
   ```

4. Write a SHA-256 checksum file for the exported files and verify it
   (`sha256sum -c`) on the destination.

The **handoff package** contains, for one speaker:

- the exported accepted WAV files and sidecars;
- `session.json` and `progress.json`;
- the checksum file;
- the prompt-set version and the repository commit it came from, plus the
  [coverage report](https://github.com/jaloliddinsb-a11y/tts/blob/main/data/recording/tg/COVERAGE.md)
  for that version;
- the notes file (equipment, room measurements, gain, incidents);
- the private consent id, and nothing else about identity.

Send it over an encrypted channel or an encrypted drive agreed in advance,
never through a public issue, pull request, or chat. The signed release
form travels separately, to the legal custodian only. Then record the set
in [data sources](../data/sources.md) with a
[datasheet](../data/datasheet-template.md), and pass the takes to the
cleaning pipeline ([data strategy](../explanation/data-strategy.md));
quality filters there are informative, not a substitute for clean capture.

## Back up with 3-2-1

Recordings of a paid session cannot be redone cheaply. Keep **three**
copies of the data (the working copy plus two backups) on **two** different
kinds of media, with **one** copy in a different physical location. Backups
are personal data too: encrypt them and restrict access like the original.

1. At the end of every sitting, copy the whole session directory and the
   notes file to the first backup.
2. Write checksums (`sha256sum`) for every file in the session directory
   and store the checksum file with each copy.
3. Verify each backup against the checksums (`sha256sum -c`) before you
   clear anything and before the next sitting. A copy that has not been
   verified does not count.
4. Copy to the off-site backup at least once per recording week, and verify
   it the same way.
5. Once per recording week, restore a few takes from a backup to a clean
   folder and play them, to prove the backup is usable.

## Troubleshooting

- **`sounddevice/PortAudio unavailable; install multivoice-recorder[capture]`**
  — the capture extra is missing or PortAudio is not installed on the
  machine. Re-run `uv sync --all-packages --extra capture`; on Linux
  install the PortAudio system package first.
- **`no prompts found in <path>`** — the directory has no `*.tsv` rows.
  Check `--prompts` and run the coverage script.
- **Every take fails `format`** — the capture device or the recorder is
  not producing 48 kHz / 24-bit / mono. Check the interface settings and
  pick the device with `--list-devices` and `--device` before recording
  more.
- **"The capture had dropouts"** — the input device reported an overflow
  or another fault, so the take cannot be accepted. Re-take it; if it
  repeats, close other audio applications, use a direct USB port rather
  than a hub, and raise the audio buffer size in the interface settings.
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
