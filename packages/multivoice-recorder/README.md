# multivoice-recorder

Studio recording kit for MultiVoice pilot voices: audio capture, immediate
quality control, and resumable session management. It records the Tajik
prompt set in `data/recording/tg/prompts/` as 48 kHz / 24-bit / mono PCM
WAV with a JSON metadata sidecar per take.

Core dependencies: `numpy` and `soundfile`. Live capture needs the
optional `capture` extra (`sounddevice` / PortAudio); it is imported
lazily so tests and CI run without audio hardware.

## Install

```bash
uv sync --all-packages --extra capture
```

## Usage

```bash
uv run multivoice-record --list-devices          # find the input device
uv run multivoice-record \
  --prompts data/recording/tg/prompts \
  --session-dir recordings/spk1 \
  --speaker spk1 --session main \
  --device "USB Interface" \
  --mic "large-diaphragm condenser" --interface "USB interface" \
  --room "treated booth" --prompt-set-version draft
```

The loop shows each prompt with its id and progress. Press Enter to
start recording and Enter to stop; QC runs immediately with Russian and
English messages. Then choose: `a` accept, `r` re-take, `s` skip,
`p` play back, `q` quit.

`--device` takes an input device index or part of its name (default: the
system default input). `--min-leading-silence` and `--min-trailing-silence`
set the minimum room-tone margins in seconds (defaults 0.05 and 0.10).

### Multi-day recording

Use **one session directory per speaker** and keep `--speaker` and
`--session` the same on every day. Run the same command again and the
recorder resumes after the last accepted prompt; there is no new
directory and no second counter to reconcile.

- The first run writes `session.json` (identity, prompt-set fingerprint,
  date of the first sitting). Later runs never rewrite it.
- Before recording anything, a resume loads the manifest and refuses a
  different speaker, session label, prompt-set version, prompt-set
  fingerprint (any change to any prompt id or text) or audio format. It
  also re-checks every accepted take: WAV and sidecar present, the WAV is
  48 kHz / 24-bit as expected, and the sidecar text equals the current
  prompt. Fix or restore the files rather than overriding the check.
- Microphone, interface and room may change between days; the values you
  pass are stored in every take's sidecar, and omitted ones are taken from
  the manifest. Each sidecar carries its own timestamps, so sittings can
  be told apart by date.
- Only one recorder can use a directory at a time (`.session.lock`); a
  lock left by a crashed process on the same machine is taken over, any
  other lock is reported with the file to delete.

### Takes, rejected takes, and export

Every recorded take is kept: `<speaker>_<session>_<prompt-id>_take<NN>.wav`
plus a `.json` sidecar with the prompt text, timestamps, room, equipment
as entered, the negotiated stream (device, rate, channels, sample
format, latency), the verified WAV container facts (subtype, rate,
channels, frames, SHA-256), capture issues, the QC report in English and
Russian, and the decision (`accepted`, `retake`, `skipped`, `quit`).
Re-takes and skipped takes stay on disk but are **not** accepted.
`progress.json` is the only record of acceptance and is written after
both files of the take are complete. Deliver accepted takes only:

```bash
uv run multivoice-record --session-dir recordings/spk1 \
  --export-accepted handoff/spk1
```

The export copies each accepted WAV and sidecar (after checking the
WAV against the SHA-256 stored in its sidecar) plus the manifest and
progress into a new empty folder.

### Capture and reliability

- The stream is opened as float32 (PortAudio has no float64 streams),
  converted to float64 for QC, and written as 24-bit PCM WAV. The WAV is
  read back and its subtype, rate and channels are verified.
- PortAudio does not report the device's native bit depth; the sidecar
  records `hardware_bit_depth: null` and the 24-bit figure describes only
  the WAV encoding. Check the interface's own settings for the real value.
- Input overflow or other callback status flags fail the take; such a take
  cannot be accepted. Empty or non-finite (NaN/Infinity) captures are
  rejected without writing a WAV. Device, playback and disk errors are
  shown in both languages and offer retry or quit; streams are closed on
  errors and on Ctrl-C.
- All files are written to a temporary file in the same directory, synced
  and renamed into place; take names (WAV and JSON) are reserved with
  exclusive creation, so nothing is overwritten. Stale `.tmp-*` files from
  a crash are cleaned on the next start. JSON is strict (no `NaN`).
- Speaker and session labels must match `[A-Za-z0-9-]{1,32}`; prompt ids
  must be `tg-<category>-NNNN`; every path is checked to stay inside the
  session directory.

### Prompt files

The recorder reads the TSV files strictly: exact header, five non-empty
fields without surrounding whitespace or control characters, an id of
the form `tg-<category>-NNNN` whose category equals the category column,
LF line endings, unique ids. This matches `scripts/prompt_coverage.py`
and is stricter about whitespace so that a validated id cannot become a
different progress key or filename. Content rules (length, alphabet,
normalized duplicates) stay with that script; run it before recording.

## Quality control

`multivoice_recorder.qc.analyze` is pure numpy and returns pass / warn /
fail per check, with English and Russian explanations: clipping
(at or above -0.1 dBFS, all channels), peak window (-12...-6 dBFS
recommended), RMS level, noise floor and SNR, leading/trailing silence
(too short fails, because speech may be cut off; too long warns), DC
offset, and the format spec (48 kHz / 24-bit / mono). Thresholds live in
`QCThresholds` with documented defaults; they are recommendations, not
physical limits.

The noise floor comes from the silent frames at the start and end of the
take; if there are fewer than 0.1 s of them, from the quietest frames
inside the take, but only when they are at least 6 dB below the overall
level. Otherwise the report says `noise_source: insufficient`, leaves
`noise_floor_dbfs` and `snr_db` empty and warns. Keep about 0.2 s of room
tone before and after each sentence. The last partial 20 ms frame is
analysed with its real duration. Empty, non-finite or mis-shaped input
raises `InvalidAudioError` instead of producing a report.

## Modules

- `qc.py` — quality checks and the typed report.
- `session.py` — manifest, identifiers, atomic writes, locking, take
  reservation, WAV I/O and verification, resume checks, export.
- `cli.py` — strict prompt loader, interactive loop, the `AudioCapture`
  protocol, and the lazy `sounddevice` backend.

See the [recording how-to](../../docs/how-to/record-a-pilot-voice.md) for
the full studio procedure and the
[speaker release template](../../docs/legal/speaker-release-template.md)
for the consent form required before recording.
