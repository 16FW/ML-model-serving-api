import asyncio

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.responses import PlainTextResponse

from src.body_limit import BodySizeLimitMiddleware, BodyTooLarge
from src.errors import ErrorCode
from src.main import CORRELATION_ID_HEADER, create_app, error_response

CHUNK = b"x" * 1024


def make_scope(path="/upload", headers=None):
    return {"type": "http", "method": "POST", "path": path, "headers": headers or []}


def too_large():
    return PlainTextResponse("too large", status_code=413)


def statuses(sent):
    return [m["status"] for m in sent if m["type"] == "http.response.start"]


def test_declared_content_length_over_the_limit_is_rejected_without_reading():
    sent = []

    async def receive():
        raise AssertionError("the body must not be read")

    async def inner(scope, receive, send):
        raise AssertionError("the app must not run")

    async def send(message):
        sent.append(message)

    app = BodySizeLimitMiddleware(inner, max_body_bytes=1000, paths=["/upload"], reject=too_large)
    asyncio.run(app(make_scope(headers=[(b"content-length", b"1001")]), receive, send))

    assert statuses(sent) == [413]


@pytest.mark.parametrize("headers", [[], [(b"content-length", b"10")]])
def test_reading_stops_as_soon_as_the_limit_is_passed(headers):
    served = 0
    sent = []

    async def receive():
        nonlocal served
        served += 1
        return {"type": "http.request", "body": CHUNK, "more_body": True}

    async def inner(scope, receive, send):
        while True:
            await receive()

    async def send(message):
        sent.append(message)

    limit = 10 * len(CHUNK)
    app = BodySizeLimitMiddleware(inner, max_body_bytes=limit, paths=["/upload"], reject=too_large)
    asyncio.run(app(make_scope(headers=headers), receive, send))

    assert served == 11  # ten chunks fit, the eleventh passes the limit and stops the read
    assert statuses(sent) == [413]


def test_a_response_the_app_sends_after_the_limit_is_dropped():
    sent = []

    async def receive():
        return {"type": "http.request", "body": CHUNK, "more_body": True}

    async def inner(scope, receive, send):
        try:
            while True:
                await receive()
        except BodyTooLarge:
            await send({"type": "http.response.start", "status": 400, "headers": []})
            await send({"type": "http.response.body", "body": b""})

    async def send(message):
        sent.append(message)

    app = BodySizeLimitMiddleware(inner, max_body_bytes=2048, paths=["/upload"], reject=too_large)
    asyncio.run(app(make_scope(), receive, send))

    assert statuses(sent) == [413]


def test_other_errors_from_the_app_are_not_swallowed():
    async def receive():
        return {"type": "http.request", "body": b"ok", "more_body": False}

    async def inner(scope, receive, send):
        await receive()
        raise RuntimeError("boom")

    async def send(message):
        pass

    app = BodySizeLimitMiddleware(inner, max_body_bytes=1000, paths=["/upload"], reject=too_large)
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(app(make_scope(), receive, send))


def test_other_paths_and_non_http_scopes_pass_through():
    seen = []

    async def receive():
        raise AssertionError("not used")

    async def inner(scope, receive, send):
        seen.append((scope["type"], scope.get("path")))

    async def send(message):
        pass

    app = BodySizeLimitMiddleware(inner, max_body_bytes=1, paths=["/upload"], reject=too_large)
    asyncio.run(app(make_scope(path="/other"), receive, send))
    asyncio.run(app({"type": "lifespan"}, receive, send))

    assert seen == [("http", "/other"), ("lifespan", None)]


def make_guarded_client(settings):
    app = FastAPI()
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_body_bytes=2000,
        paths=["/upload"],
        reject=lambda: error_response(settings, ErrorCode.FILE_TOO_LARGE, "Too large.", {}),
    )

    @app.post("/upload")
    async def upload(request: Request):
        async with request.form() as form:
            return {"size": form["file"].size}

    @app.post("/other")
    async def other(request: Request):
        return {"size": len(await request.body())}

    return TestClient(app)


def test_an_upload_within_the_limit_passes(settings):
    files = {"file": ("a.bin", b"x" * 500, "application/octet-stream")}
    response = make_guarded_client(settings).post("/upload", files=files)

    assert response.status_code == 200
    assert response.json() == {"size": 500}


def test_an_upload_over_the_limit_gets_the_standard_413(settings):
    files = {"file": ("a.bin", b"x" * 3000, "application/octet-stream")}
    response = make_guarded_client(settings).post("/upload", files=files)

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_unguarded_paths_accept_large_bodies(settings):
    response = make_guarded_client(settings).post("/other", content=b"x" * 3000)
    assert response.json() == {"size": 3000}


def test_oversized_body_in_the_real_app_has_a_correlation_id(settings):
    small = settings.model_copy(update={"max_file_size_mb": 1})
    client = TestClient(create_app(small, load_model=False))

    response = client.post("/predict", content=b"x" * (small.max_body_bytes + 1))

    assert response.status_code == 413
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "FILE_TOO_LARGE"
    assert body["error"]["details"] == {"max_file_size_mb": 1}
    assert body["error"]["correlation_id"] == response.headers[CORRELATION_ID_HEADER]


def test_uploads_up_to_the_limit_stay_in_memory(settings):
    app = create_app(settings, load_model=False)

    @app.post("/_probe")
    async def probe(request: Request):
        async with request.form() as form:
            upload = form["file"]
            return {"rolled_to_disk": upload.file._rolled, "size": upload.size}

    data = b"x" * (5 * 1024 * 1024)
    files = {"file": ("a.bin", data, "application/octet-stream")}
    response = TestClient(app).post("/_probe", files=files)

    assert response.json() == {"rolled_to_disk": False, "size": len(data)}
