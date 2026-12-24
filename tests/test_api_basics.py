import json
import logging
import re
import time

import torch
from fastapi.testclient import TestClient

from src.errors import AppError, ErrorCode
from src.logging_config import correlation_id_var
from src.main import CORRELATION_ID_HEADER, REQUEST_ID_HEADER, create_app
from src.model_loader import ModelService

UUID_PATTERN = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
TIMESTAMP_PATTERN = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z"


def fake_builder(name):
    return torch.nn.Identity(), (lambda img: None), []


def loaded_service(settings):
    service = ModelService(settings, builder=fake_builder)
    service.load()
    return service


def make_client(settings, service):
    return TestClient(create_app(settings, service, load_model=False))


def make_client_with_test_routes(settings):
    app = create_app(settings, loaded_service(settings), load_model=False)

    @app.get("/_busy")
    def busy():
        raise AppError(ErrorCode.SERVER_BUSY, "Busy.", {"queue": 3})

    @app.get("/_too_large")
    def too_large():
        raise AppError(ErrorCode.FILE_TOO_LARGE, "Too large.")

    @app.get("/_crash")
    def crash():
        raise RuntimeError("secret internal detail")

    @app.get("/_cid")
    async def cid():
        return {"correlation_id": correlation_id_var.get()}

    return TestClient(app)


def test_health_is_healthy_when_model_is_ready(settings):
    response = make_client(settings, loaded_service(settings)).get("/health")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"status", "model_loaded", "model_name", "uptime_seconds", "timestamp"}
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_name"] == settings.model_name
    assert body["uptime_seconds"] >= 0
    assert re.fullmatch(TIMESTAMP_PATTERN, body["timestamp"])
    assert "Retry-After" not in response.headers


def test_health_is_503_with_retry_after_while_loading(settings):
    service = ModelService(settings, builder=fake_builder)
    response = make_client(settings, service).get("/health")

    assert response.status_code == 503
    body = response.json()
    assert set(body) == {"status", "model_loaded", "reason", "timestamp"}
    assert body["status"] == "unhealthy"
    assert body["model_loaded"] is False
    assert body["reason"] == "Model is loading"
    assert response.headers["Retry-After"] == str(settings.retry_after_seconds)


def test_health_is_503_with_retry_after_when_load_failed(settings):
    def broken_builder(name):
        raise RuntimeError("boom")

    service = ModelService(settings, builder=broken_builder)
    service.load()
    response = make_client(settings, service).get("/health")

    assert response.status_code == 503
    assert response.json()["reason"] == "Model failed to load"
    assert response.json()["model_loaded"] is False
    assert response.headers["Retry-After"] == str(settings.retry_after_seconds)


def test_info_is_available_before_the_model_is_loaded(settings):
    service = ModelService(settings, builder=fake_builder)
    response = make_client(settings, service).get("/info")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"model", "api", "limits"}
    assert set(body["model"]) == {"name", "framework", "version", "input_shape", "output_classes"}
    assert body["model"]["input_shape"] == [1, 3, 224, 224]
    assert body["model"]["output_classes"] == 1000
    assert body["api"]["endpoints"] == ["POST /predict", "GET /health", "GET /info"]
    assert body["limits"] == {
        "max_file_size_mb": settings.max_file_size_mb,
        "max_image_dimension": settings.max_image_dimension,
        "timeout_seconds": settings.request_timeout_seconds,
    }


def test_retryable_app_error_follows_the_error_format(settings):
    response = make_client_with_test_routes(settings).get("/_busy")

    assert response.status_code == 503
    body = response.json()
    assert body["success"] is False
    assert set(body["error"]) == {"code", "message", "correlation_id", "timestamp", "details"}
    assert body["error"]["code"] == "SERVER_BUSY"
    assert body["error"]["message"] == "Busy."
    assert body["error"]["details"] == {"queue": 3}
    assert body["error"]["correlation_id"] == response.headers[CORRELATION_ID_HEADER]
    assert re.fullmatch(TIMESTAMP_PATTERN, body["error"]["timestamp"])
    assert response.headers["Retry-After"] == str(settings.retry_after_seconds)


def test_non_retryable_app_error_has_no_retry_after(settings):
    response = make_client_with_test_routes(settings).get("/_too_large")

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert response.json()["error"]["details"] == {}
    assert "Retry-After" not in response.headers


def test_unexpected_error_becomes_a_safe_500(settings, caplog):
    with caplog.at_level(logging.ERROR):
        response = make_client_with_test_routes(settings).get("/_crash")

    assert response.status_code == 500
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "INTERNAL_ERROR"
    assert body["error"]["correlation_id"] == response.headers[CORRELATION_ID_HEADER]
    assert "secret internal detail" not in response.text
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)


def test_every_response_has_a_correlation_id_that_reaches_the_handler(settings):
    response = make_client_with_test_routes(settings).get("/_cid")

    correlation_id = response.headers[CORRELATION_ID_HEADER]
    assert re.fullmatch(UUID_PATTERN, correlation_id)
    assert response.json() == {"correlation_id": correlation_id}


def test_correlation_ids_are_unique_per_request(settings):
    client = make_client_with_test_routes(settings)
    first = client.get("/_cid").headers[CORRELATION_ID_HEADER]
    second = client.get("/_cid").headers[CORRELATION_ID_HEADER]
    assert first != second


def test_client_request_id_is_used_as_correlation_id(settings):
    client = make_client_with_test_routes(settings)
    response = client.get("/_cid", headers={REQUEST_ID_HEADER: "req-12345678"})

    assert response.headers[CORRELATION_ID_HEADER] == "req-12345678"
    assert response.json() == {"correlation_id": "req-12345678"}


def test_unsafe_client_request_id_is_ignored(settings):
    client = make_client_with_test_routes(settings)
    for bad in ["has space", "x" * 65, "semi;colon"]:
        response = client.get("/_cid", headers={REQUEST_ID_HEADER: bad})
        assert re.fullmatch(UUID_PATTERN, response.headers[CORRELATION_ID_HEADER])


def test_json_is_indented_in_development(settings):
    response = make_client(settings, loaded_service(settings)).get("/health")

    assert settings.environment == "development"
    assert "\n  " in response.text
    assert json.loads(response.text)["status"] == "healthy"


def test_json_is_compact_in_production(settings):
    production = settings.model_copy(update={"environment": "production"})
    response = make_client(production, loaded_service(production)).get("/health")

    assert "\n" not in response.text
    assert ": " not in response.text
    assert json.loads(response.text)["status"] == "healthy"


def test_model_loads_in_the_background_on_startup(settings):
    app = create_app(settings, ModelService(settings, builder=fake_builder))
    with TestClient(app) as client:
        for _ in range(100):
            if client.get("/health").status_code == 200:
                break
            time.sleep(0.05)
        assert client.get("/health").status_code == 200
