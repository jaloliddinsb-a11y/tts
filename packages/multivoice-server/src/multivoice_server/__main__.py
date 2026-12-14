"""CLI entry point: multivoice-server (or python -m multivoice_server)."""

import argparse

import uvicorn

from multivoice_server.app import create_app
from multivoice_server.settings import Settings


def main(argv: list[str] | None = None) -> int:
    """Run the inference server with uvicorn."""
    parser = argparse.ArgumentParser(prog="multivoice-server", description=__doc__)
    parser.add_argument("--host", default=None, help="bind address")
    parser.add_argument("--port", type=int, default=None, help="bind port")
    args = parser.parse_args(argv)
    settings = Settings()
    if args.host is not None:
        settings.host = args.host
    if args.port is not None:
        settings.port = args.port
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
