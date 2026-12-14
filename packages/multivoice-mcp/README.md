# multivoice-mcp

Local MCP server (stdio) for MultiVoice. It is a client of the
MultiVoice Cloud API, not a local inference wrapper. Configuration and
tool schemas: `docs/how-to/use-mcp.md`.

## Run

```bash
export MULTIVOICE_API_KEY="your-api-key"
uvx multivoice-mcp
```

Claude Desktop / Claude Code and any stdio-capable MCP client work
with the same command. `MULTIVOICE_API_BASE_URL` overrides the API
base URL.

## Tools

`synthesize`, `list_voices`, `clone_voice` (two-step consent flow),
`get_job`, `get_usage` — all accept `language` (BCP 47, default `tg`);
`audio` matches the REST API object and is validated against your
plan's `audio_quality` entitlement. Errors carry the REST problem
codes (`quota_exceeded`, `text_too_long`, …).
