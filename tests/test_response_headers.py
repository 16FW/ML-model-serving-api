import re

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.main import CORRELATION_ID_HEADER, create_app
from src.model_loader import ModelService
from src.schemas import HealthResponse

SECURITY = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "x-xss-protection": "1; mode=block",
}


def fake_builder(name):
    return torch.nn.Identity(), (lambda img: None), []


def check_common_headers(response):
    assert re.fullmatch(r"\d+ms", response.headers["x-response-time"])
    assert CORRELATION_ID_HEADER.lower() in response.headers
    for name, value in SECURITY.items():
        assert response.headers[name] == value


def test_every_kind_of_response_carries_the_standard_headers(settings):
    small = settings.model_copy(update={"max_file_size_mb": 1})
    app = create_app(small, load_model=False)

    @app.get("/_crash")
    def crash():
        raise RuntimeError("boom")

    client = TestClient(app)
    responses = [
        client.get("/health"),  # 503, the model is not loaded
        client.get("/nope"),  # 404
        client.post("/health"),  # 405
        client.post("/predict", content=b"x" * (small.max_body_bytes + 1)),  # 413
        client.get("/_crash"),  # 500
    ]

    assert [r.status_code for r in responses] == [503, 404, 405, 413, 500]
    for response in responses:
        check_common_headers(response)


def test_a_healthy_response_carries_the_standard_headers(settings):
    service = ModelService(settings, builder=fake_builder)
    service.load()
    response = TestClient(create_app(settings, service, load_model=False)).get("/health")

    assert response.status_code == 200
    check_common_headers(response)


def test_info_lists_endpoint_paths_only(settings):
    response = TestClient(create_app(settings, load_model=False)).get("/info")
    assert response.json()["api"]["endpoints"] == ["/predict", "/health", "/info"]


def test_response_schemas_reject_undeclared_fields():
    with pytest.raises(ValidationError):
        HealthResponse(status="healthy", model_loaded=True, timestamp="t", mistyped_field=1)
