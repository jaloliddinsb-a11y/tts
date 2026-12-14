"""FastAPI application factory.

Synthesis returns an RFC 9457 problem response (501) until a model is
loaded; health and readiness endpoints are live.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from multivoice_server.log import configure_logging
from multivoice_server.settings import Settings

PROBLEM_JSON = "application/problem+json"


class SynthesizeBody(BaseModel):
    """Request body of POST /v1/synthesize (matches the cloud API shape)."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    voice_id: str | None = None
    language: str = "tg"
    model: str = "multivoice-flow"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: float = Field(default=0.0, ge=-12.0, le=12.0)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the inference server application.

    Args:
        settings: Runtime settings; defaults are loaded from the environment.

    Returns:
        The configured FastAPI application.
    """
    resolved = settings if settings is not None else Settings()
    configure_logging(resolved.log_level)
    logger = logging.getLogger("multivoice_server.app")
    app = FastAPI(title="MultiVoice inference server", version="0.0.1")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        """Readiness probe: 200 only when a model is loaded."""
        loaded = resolved.model_dir is not None and resolved.ready
        payload = {"status": "ready" if loaded else "not_ready", "model_loaded": loaded}
        return JSONResponse(payload, status_code=200 if loaded else 503)

    @app.post("/v1/synthesize", status_code=501)
    def synthesize(body: SynthesizeBody, request: Request) -> JSONResponse:
        """Synthesis placeholder: RFC 9457 problem until a model is loaded."""
        if len(body.text) > resolved.max_text_chars:
            problem = {
                "type": "urn:multivoice:problem:text-too-long",
                "title": "Text too long",
                "status": 422,
                "detail": f"Text exceeds the {resolved.max_text_chars}-character limit.",
                "instance": request.url.path,
                "code": "text_too_long",
            }
            return JSONResponse(problem, status_code=422, media_type=PROBLEM_JSON)
        logger.info(
            "synthesis requested",
            extra={"language": body.language, "characters": len(body.text)},
        )
        problem = {
            "type": "urn:multivoice:problem:model-not-loaded",
            "title": "Model not loaded",
            "status": 501,
            "detail": "No model is loaded; synthesis is not implemented yet.",
            "instance": request.url.path,
            "code": "model_not_loaded",
        }
        return JSONResponse(problem, status_code=501, media_type=PROBLEM_JSON)

    return app
