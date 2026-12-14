# multivoice-audio

Open audio-render post-processing for MultiVoice (Apache-2.0): the
community gets the same quality pipeline as the hosted service.
numpy + soxr only.

## Pipeline

1. **Resampling** (`resample`) — high-quality soxr conversion,
   24 → 48 kHz for paid tiers. This is resampling, not spectral
   bandwidth extension; a BWE model / native 48 kHz vocoder
   (`multivoice-vocoder-48k`) is planned in `multivoice-models`.
2. **Loudness normalization** (`normalize_loudness`) — EBU R128 target
   (−16 LUFS speech, −14 social) using a documented ungated-RMS
   approximation with the BS.1770 K-weighting offset; a gated
   measurement is planned.
3. **Peak limiting** (`limit_true_peak`) — sample-peak approximation
   of true-peak limiting (oversampling planned).
4. **Stereo rendering** (`render_stereo`) — subtle early reflections
   plus mid/side widening, **mono-compatible**: the (L+R)/2 downmix is
   gain-matched to the input loudness (tested within 1 dB).

`AudioRenderSpec(sample_rate, channels, spatial, bit_depth, ...)`
mirrors the API/MCP `audio` object; `render(audio, sample_rate, spec)`
runs the pipeline and returns frames x channels float samples.

## Planned (not implemented here)

- `binaural` (HRTF) and `surround_5_1` rendering — Phase 2.
- First-order Ambisonics (AmbiX) — Phase 3.
- Encoding to WAV/FLAC/MP3/Opus and bit-depth packing.
- Bandwidth extension model and gated loudness measurement.

## Usage

```python
import numpy as np

from multivoice_audio import AudioRenderSpec, render

mono = np.zeros(24000, dtype=np.float64)  # vocoder output
spec = AudioRenderSpec(sample_rate=48000, channels=2, spatial="stereo", bit_depth=24)
stereo = render(mono, 24000, spec)
```
