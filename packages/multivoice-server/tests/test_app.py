from pathlib import Path

from fastapi.testclient import TestClient

from multivoice_server import Settings, create_app


def _client(settings: Settings | None = None) -> TestClient:
    return TestClient(create_app(settings))


def test_healthz() -> None:
    response = _client().get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_not_ready() -> None:
    response = _client().get("/readyz")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False


def test_readyz_ready() -> None:
    settings = Settings(model_dir=Path("/models"), ready=True)
    response = _client(settings).get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model_loaded": True}


def test_synthesize_returns_501_problem() -> None:
    response = _client().post("/v1/synthesize", json={"text": "Салом", "voice_id": "v1"})
    assert response.status_code == 501
    assert response.headers["content-type"].startswith("application/problem+json")
    problem = response.json()
    assert problem["type"] == "urn:multivoice:problem:model-not-loaded"
    assert problem["title"] == "Model not loaded"
    assert problem["status"] == 501
    assert problem["code"] == "model_not_loaded"
    assert problem["instance"] == "/v1/synthesize"


def test_synthesize_rejects_empty_text() -> None:
    response = _client().post("/v1/synthesize", json={"text": ""})
    assert response.status_code == 422


def test_synthesize_rejects_unknown_fields() -> None:
    response = _client().post("/v1/synthesize", json={"text": "Салом", "bogus": 1})
    assert response.status_code == 422


def test_synthesize_rejects_invalid_speed() -> None:
    response = _client().post("/v1/synthesize", json={"text": "Салом", "speed": 3.0})
    assert response.status_code == 422


def test_synthesize_rejects_text_over_default_limit() -> None:
    response = _client().post("/v1/synthesize", json={"text": "а" * 5001})
    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/problem+json")
    problem = response.json()
    assert problem["type"] == "urn:multivoice:problem:text-too-long"
    assert problem["status"] == 422
    assert problem["code"] == "text_too_long"
    assert problem["instance"] == "/v1/synthesize"


def test_synthesize_accepts_text_at_default_limit() -> None:
    response = _client().post("/v1/synthesize", json={"text": "а" * 5000})
    assert response.status_code == 501


def test_synthesize_text_limit_is_configurable() -> None:
    client = _client(Settings(max_text_chars=10))
    assert client.post("/v1/synthesize", json={"text": "а" * 10}).status_code == 501
    response = client.post("/v1/synthesize", json={"text": "а" * 11})
    assert response.status_code == 422
    assert response.json()["code"] == "text_too_long"
