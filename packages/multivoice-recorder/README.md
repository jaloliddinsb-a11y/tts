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
uv run multivoice-record \
  --prompts data/recording/tg/prompts \
  --session-dir recordings/spk1/s01 \
  --speaker spk1 --session s01 \
  --mic "large-diaphragm condenser" --interface "USB interface" \
  --room "treated booth" --prompt-set-version draft
```

The loop shows each prompt with its id and progress. Press Enter to
start recording and Enter to stop; QC runs immediately with Russian and
English messages. Then choose: `a` accept, `r` re-take, `s` skip,
`p` play back, `q` quit. Accepted prompts are recorded in
`progress.json` and skipped on resume, so a session can span several
days. Re-takes increment the take number.

Takes are named `<speaker>_<session>_<prompt-id>_take<NN>.wav`; each has a
`.json` sidecar with the prompt text, timestamps, device info, and the QC
report.

## Quality control

`multivoice_recorder.qc.analyze` is pure numpy and returns pass / warn /
fail per check: clipping (≥ −0.1 dBFS), peak window (−12…−6 dBFS
recommended), RMS level, noise floor and SNR (from the quietest 20 ms
frames), leading/trailing silence, DC offset, and the format spec
(48 kHz / 24-bit / mono). Thresholds live in `QCThresholds` with
documented defaults; they are recommendations, not physical limits.

## Modules

- `qc.py` — quality checks and the typed report.
- `session.py` — manifest, take naming, sidecars, progress, WAV I/O.
- `cli.py` — interactive loop, the `AudioCapture` protocol, and the
  lazy `sounddevice` backend.

See the [recording how-to](../../docs/how-to/record-a-pilot-voice.md) for
the full studio procedure and the
[speaker release template](../../docs/legal/speaker-release-template.md)
for the consent form required before recording.
