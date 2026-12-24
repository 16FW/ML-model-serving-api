import logging
import re
import time

import torch
from fastapi.testclient import TestClient

from src.errors import AppError, ErrorCode
from src.logging_config import correlation_id_var
from src.main import REQUEST_ID_HEADER, create_app
from src.model_loader import ModelService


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
    assert response.json() == {"status": "healthy"}


def test_health_is_503_with_retry_after_while_loading(settings):
    service = ModelService(settings, builder=fake_builder)
    response = make_client(settings, service).get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unhealthy", "reason": "Model is loading"}
    assert response.headers["Retry-After"] == str(settings.retry_after_seconds)


def test_health_is_503_without_retry_after_when_load_failed(settings):
    def broken_builder(name):
        raise RuntimeError("boom")

    service = ModelService(settings, builder=broken_builder)
    service.load()
    response = make_client(settings, service).get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unhealthy", "reason": "Model failed to load"}
    assert "Retry-After" not in response.headers


def test_info_is_available_before_the_model_is_loaded(settings):
    service = ModelService(settings, builder=fake_builder)
    response = make_client(settings, service).get("/info")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "name",
        "framework",
        "version",
        "weights",
        "input_shape",
        "output_classes",
    }
    assert body["input_shape"] == [1, 3, 224, 224]
    assert body["output_classes"] == 1000


def test_retryable_app_error_has_retry_after(settings):
    response = make_client_with_test_routes(settings).get("/_busy")

    assert response.status_code == 503
    assert response.json() == {
        "error": {"code": "SERVER_BUSY", "message": "Busy.", "details": {"queue": 3}}
    }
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
    assert response.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "secret internal detail" not in response.text
    assert REQUEST_ID_HEADER in response.headers
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)


def test_every_response_has_a_request_id_that_reaches_the_handler(settings):
    client = make_client_with_test_routes(settings)
    response = client.get("/_cid")

    request_id = response.headers[REQUEST_ID_HEADER]
    assert re.fullmatch(r"[0-9a-f]{32}", request_id)
    assert response.json() == {"correlation_id": request_id}


def test_request_ids_are_unique_per_request(settings):
    client = make_client_with_test_routes(settings)
    first = client.get("/_cid").headers[REQUEST_ID_HEADER]
    second = client.get("/_cid").headers[REQUEST_ID_HEADER]
    assert first != second


def test_model_loads_in_the_background_on_startup(settings):
    app = create_app(settings, ModelService(settings, builder=fake_builder))
    with TestClient(app) as client:
        for _ in range(100):
            if client.get("/health").status_code == 200:
                break
            time.sleep(0.05)
        assert client.get("/health").status_code == 200
