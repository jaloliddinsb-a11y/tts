"""Stdio MCP server wiring: registers the tools over a cloud client."""

from mcp.server.mcpserver import MCPServer

from multivoice import Client
from multivoice.models import AudioOptions, ModelFamily, VoiceKind
from multivoice_mcp import tools


def build_server(client: tools.CloudClient) -> MCPServer[object]:
    """Build the MCP server with all MultiVoice tools registered.

    Args:
        client: Cloud API client (multivoice.Client or a test fake).

    Returns:
        An MCPServer exposing synthesize, list_voices, clone_voice,
        get_job, and get_usage.
    """
    server = MCPServer[object]("multivoice")

    def synthesize(
        text: str,
        voice_id: str | None = None,
        language: str = "tg",
        model: ModelFamily | None = None,
        audio: AudioOptions | None = None,
        speed: float = 1.0,
        pitch: float = 0.0,
    ) -> dict[str, object]:
        """Synthesize speech; returns audio content plus a job reference."""
        return tools.synthesize(
            client,
            text,
            voice_id,
            language=language,
            model=model,
            audio=audio,
            speed=speed,
            pitch=pitch,
        )

    def list_voices(
        language: str | None = None, kind: VoiceKind | None = None
    ) -> dict[str, object]:
        """List preset voices and your clones; kind is preset or clone."""
        return tools.list_voices(client, language=language, kind=kind)

    def clone_voice(
        name: str,
        challenge_id: str | None = None,
        sample: str | None = None,
        consent_recording: str | None = None,
    ) -> dict[str, object]:
        """Clone a voice with verified consent: challenge, then base64 recordings."""
        return tools.clone_voice(
            client,
            name,
            challenge_id=challenge_id,
            sample=sample,
            consent_recording=consent_recording,
        )

    def get_job(job_id: str) -> dict[str, object]:
        """Get synthesis job status: queued, running, succeeded, or failed."""
        return tools.get_job(client, job_id)

    def get_usage() -> dict[str, object]:
        """Get usage counters and plan limits; null limits mean unlimited."""
        return tools.get_usage(client)

    server.add_tool(synthesize, name="synthesize")
    server.add_tool(list_voices, name="list_voices")
    server.add_tool(clone_voice, name="clone_voice")
    server.add_tool(get_job, name="get_job")
    server.add_tool(get_usage, name="get_usage")
    return server


def main() -> None:
    """Run the local stdio MCP server (console script: multivoice-mcp)."""
    client = Client()
    build_server(client).run(transport="stdio")
