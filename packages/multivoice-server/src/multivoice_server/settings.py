"""Server settings, loaded from MULTIVOICE_SERVER_* environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration of the inference server.

    Attributes:
        host: Bind address.
        port: Bind port.
        log_level: Root log level name.
        model_dir: Directory with released safetensors weights, if any.
        ready: Whether a model is loaded and the server can synthesize.
        max_text_chars: Maximum length of the synthesis text.
    """

    model_config = SettingsConfigDict(env_prefix="MULTIVOICE_SERVER_")

    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    model_dir: Path | None = None
    ready: bool = False
    max_text_chars: int = 5000
