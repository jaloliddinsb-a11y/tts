"""MultiVoice inference server: local/self-hosted synthesis."""

from multivoice_server.app import create_app
from multivoice_server.settings import Settings

__version__ = "0.0.1"

__all__ = ["Settings", "__version__", "create_app"]
