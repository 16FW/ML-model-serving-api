import asyncio
import io
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.main import create_app


def png_bytes(size=(64, 48)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeService:
    """Stands in for ModelService: no weights, and inference can be blocked."""

    def __init__(self, transform, ready=True, state="ready", fail_with=None, release=None):
        self.transform = transform
        self.is_ready = ready
        self.state = state
        self.failure_reason = "Model failed to load"
        self.fail_with = fail_with
        self.release = release
        self.calls = 0

    def predict(self, tensor, top_k):
        self.calls += 1
        if self.release is not None:
            self.release.wait(timeout=10)
        if self.fail_with is not None:
            raise self.fail_with
        return [
            {"rank": i + 1, "class_name": f"class_{i}", "confidence": 0.123456789 / (i + 1)}
            for i in range(top_k)
        ]


@pytest.fixture
def build(settings, transform):
    def _build(service=None, **overrides):
        cfg = settings.model_copy(update=overrides)
        svc = service or FakeService(transform)
        return create_app(settings=cfg, service=svc, load_model=False)

    return _build


def post(client, data=None, top_k=None, name="a.png"):
    files = {"file": (name, png_bytes() if data is None else data, "image/png")}
    form = {} if top_k is None else {"top_k": top_k}
    return client.post("/predict", files=files, data=form)


def test_success_shape_and_headers(build):
    app = build()
    with TestClient(app) as client:
        response = post(client, top_k="3")
    body = response.json()
    assert response.status_code == 200
    assert body["success"] is True
    assert [p["rank"] for p in body["predictions"]] == [1, 2, 3]
    assert set(body["predictions"][0]) == {"rank", "class_name", "confidence"}
    assert isinstance(body["latency_ms"], int)
    assert body["timestamp"].endswith("Z")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-correlation-id"]
    assert response.headers["x-response-time"].isdigit()
    assert response.headers["x-content-type-options"] == "nosniff"
    assert not app.state.gate.is_full


def test_top_k_defaults_to_five(build):
    with TestClient(build()) as client:
        body = post(client).json()
    assert len(body["predictions"]) == 5


def test_confidence_is_rounded_and_ordered(build):
    with TestClient(build()) as client:
        body = post(client, top_k="2").json()
    assert [p["confidence"] for p in body["predictions"]] == [0.1235, 0.0617]


def test_missing_file_is_reported_before_bad_top_k(build):
    with TestClient(build()) as client:
        response = client.post("/predict", data={"top_k": "abc"}, files={"other": ("x", b"1")})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "MISSING_FILE"


def test_json_request_is_unsupported_media_type(build):
    with TestClient(build()) as client:
        response = client.post("/predict", json={})
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_malformed_multipart_uses_the_error_format(build):
    with TestClient(build()) as client:
        response = client.post(
            "/predict", content=b"garbage", headers={"Content-Type": "multipart/form-data"}
        )
    body = response.json()
    assert response.status_code == 400
    assert body["success"] is False
    assert body["error"]["correlation_id"]


def test_empty_file(build):
    with TestClient(build()) as client:
        response = post(client, data=b"")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "EMPTY_FILE"


def test_file_over_the_limit_but_inside_the_body_limit(build):
    app = build(max_file_size_mb=1)
    with TestClient(app) as client:
        response = post(client, data=b"x" * (1024 * 1024 + 1000))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"


@pytest.mark.parametrize("value", ["abc", "0", "11", "-1", "1.5"])
def test_invalid_top_k(build, value):
    with TestClient(build()) as client:
        response = post(client, top_k=value)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_PARAMETER"


def test_model_not_ready(build, transform):
    service = FakeService(transform, ready=False, state="loading")
    with TestClient(build(service=service)) as client:
        response = post(client)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_NOT_READY"
    assert response.json()["error"]["details"]["reason"] == "Model is loading"
    assert "retry-after" in response.headers


def test_out_of_memory(build, transform):
    app = build(service=FakeService(transform, fail_with=MemoryError()))
    with TestClient(app) as client:
        response = post(client)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "OUT_OF_MEMORY"
    assert response.headers["retry-after"] == str(app.state.settings.retry_after_seconds)
    assert not app.state.gate.is_full


def wait_until(condition, seconds=3.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_timeout_keeps_the_slot_until_the_work_ends(build, transform):
    release = threading.Event()
    service = FakeService(transform, release=release)
    app = build(
        service=service,
        request_timeout_seconds=0.3,
        queue_wait_timeout_seconds=0.2,
        max_concurrent_predictions=1,
    )
    try:
        with TestClient(app) as client:
            first = post(client)
            assert first.status_code == 504
            assert first.json()["error"]["code"] == "TIMEOUT"
            # The request is over, but its thread still runs, so the slot stays taken.
            assert app.state.gate.is_full

            second = post(client)
            assert second.status_code == 503
            assert second.json()["error"]["code"] == "SERVER_BUSY"
            expected = str(app.state.settings.busy_retry_after_seconds)
            assert second.headers["retry-after"] == expected

            release.set()
            assert wait_until(lambda: not app.state.gate.is_full)
            service.release = None
            assert post(client).status_code == 200
    finally:
        release.set()


def test_empty_top_k_means_default(build):
    # An empty form value is read by FastAPI as "not sent", so the default applies.
    with TestClient(build()) as client:
        response = post(client, top_k="")
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 5


def test_blank_top_k_is_invalid_but_empty_is_default(build):
    with TestClient(build()) as client:
        blank = post(client, top_k=" ")
        empty = post(client, top_k="")
    assert blank.status_code == 400
    assert blank.json()["error"]["code"] == "INVALID_PARAMETER"
    assert empty.status_code == 200


def test_slot_obtained_after_the_deadline_starts_no_work(build, transform, caplog):
    service = FakeService(transform)
    app = build(service=service, request_timeout_seconds=0.2, queue_wait_timeout_seconds=0.2)
    gate = app.state.gate
    original = gate.acquire

    async def late_acquire(timeout):
        await original(timeout)
        await asyncio.sleep(0.3)  # the slot is ours, but the deadline passes meanwhile

    gate.acquire = late_acquire
    with TestClient(app) as client:
        response = post(client)
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "TIMEOUT"
    assert service.calls == 0
    assert not gate.is_full
    assert "closed file" not in caplog.text
