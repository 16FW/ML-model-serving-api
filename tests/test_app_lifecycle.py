import logging
import time

import pytest
import torch
from fastapi.testclient import TestClient
from starlette.formparsers import MultiPartParser

from src.errors import AppError, ErrorCode
from src.main import create_app
from src.model_loader import ModelService


def builder_taking(seconds):
    def builder(name):
        time.sleep(seconds)
        return torch.nn.Identity(), (lambda img: None), []

    return builder


@pytest.mark.parametrize(
    "code,level",
    [
        (ErrorCode.MISSING_FILE, logging.WARNING),
        (ErrorCode.SERVER_BUSY, logging.WARNING),
        (ErrorCode.TIMEOUT, logging.WARNING),
        (ErrorCode.OUT_OF_MEMORY, logging.ERROR),
        (ErrorCode.MODEL_ERROR, logging.ERROR),
    ],
)
def test_failures_are_logged_at_the_level_for_their_code(settings, caplog, code, level):
    app = create_app(settings, load_model=False)

    @app.get("/_raise")
    def raise_it():
        raise AppError(code, "x")

    with caplog.at_level(logging.DEBUG):
        TestClient(app).get("/_raise")

    records = [r for r in caplog.records if r.name == "src.main" and code.value in r.getMessage()]
    assert [r.levelno for r in records] == [level]


def test_uptime_counts_from_the_start_of_serving(settings):
    service = ModelService(settings, builder=builder_taking(0))
    service.load()
    app = create_app(settings, service, load_model=False)
    time.sleep(0.4)  # time between creating the app and starting the server

    with TestClient(app) as client:
        uptime = client.get("/health").json()["uptime_seconds"]

    assert uptime < 0.3


def test_shutdown_waits_for_a_load_that_is_almost_done(settings, monkeypatch, caplog):
    monkeypatch.setattr("src.main.SHUTDOWN_LOAD_WAIT_SECONDS", 2.0)
    service = ModelService(settings, builder=builder_taking(0.2))

    with caplog.at_level(logging.WARNING):
        with TestClient(create_app(settings, service)):
            pass

    assert service.is_ready
    assert not any("did not finish" in r.getMessage() for r in caplog.records)


def test_shutdown_abandons_a_load_that_takes_too_long(settings, monkeypatch, caplog):
    monkeypatch.setattr("src.main.SHUTDOWN_LOAD_WAIT_SECONDS", 0.05)
    service = ModelService(settings, builder=builder_taking(0.3))

    with caplog.at_level(logging.WARNING):
        with TestClient(create_app(settings, service)):
            pass

    assert any("did not finish" in r.getMessage() for r in caplog.records)


def test_creating_the_app_twice_sets_the_same_spool_threshold(settings):
    create_app(settings, load_model=False)
    first = MultiPartParser.spool_max_size
    create_app(settings, load_model=False)

    assert MultiPartParser.spool_max_size == first == settings.max_body_bytes
