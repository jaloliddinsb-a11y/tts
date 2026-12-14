# multivoice-server

Local/self-hosted MultiVoice inference server. Skeleton: health and
readiness are live; synthesis returns an RFC 9457 `application/problem+json`
response with status 501 until a model is loaded (Phase 1).

## Run

```bash
uv run multivoice-server --port 8000
# or
uv run python -m multivoice_server --port 8000
```

## Endpoints

| Endpoint | Behavior |
|---|---|
| `GET /healthz` | liveness, always 200 |
| `GET /readyz` | 200 when a model is loaded, else 503 |
| `POST /v1/synthesize` | 501 problem+json (`model_not_loaded`) until models land |

## Configuration

Settings come from `MULTIVOICE_SERVER_*` environment variables
(pydantic-settings): `HOST`, `PORT`, `LOG_LEVEL`, `MODEL_DIR`, `READY`.
Logging is structured key=value on stderr.

Planned: model loading from safetensors, streaming synthesis
(SSE/chunked), watermarking, ONNX/TensorRT backends.
