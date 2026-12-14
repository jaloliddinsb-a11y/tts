# multivoice-sdk

Python client for the MultiVoice Cloud API
(`https://voice.ebusinessglobe.com/api/v1`), matching
`docs/reference/openapi.yaml`. Import module: `multivoice`.

```python
from multivoice import Client

client = Client()  # reads MULTIVOICE_API_KEY
result = client.synthesize(
    text="Салом, ҷаҳон!",
    voice_id="voice_123",
    audio={"format": "wav", "sample_rate": 48000, "channels": 2, "spatial": "stereo"},
)
result.save("speech.wav")

for event in client.stream(text="Салом!", voice_id="voice_123"):
    ...  # StreamChunk (base64 pcm16), then StreamDone
```

- `Client` / `AsyncClient`: `synthesize`, `stream`, `list_voices`,
  `get_job`, `get_usage`, `create_clone` (two-step consent flow),
  `delete_voice`. All synthesis calls take `language` (BCP 47,
  default `tg`).
- Typed pydantic v2 models; errors parsed from RFC 9457 problem+json
  (`QuotaExceededError`, `RateLimitError` with `retry_after`, …).
- Retries with exponential backoff on 429/5xx, honoring `Retry-After`;
  streaming is not auto-retried (use `idempotency_key`).
- The API key comes from `MULTIVOICE_API_KEY` when not passed and is
  never logged. `MULTIVOICE_API_BASE_URL` overrides the base URL.
