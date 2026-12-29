from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.main import CORRELATION_ID_HEADER, create_app

ERROR_KEYS = {"code", "message", "correlation_id", "timestamp", "details"}


def make_client(settings):
    app = create_app(settings, load_model=False)

    @app.get("/_typed")
    def typed(n: int):
        return {"n": n}

    @app.get("/_bad_body")
    def bad_body():
        raise HTTPException(status_code=400, detail="bad body")

    @app.get("/_framework_5xx")
    def framework_5xx():
        raise HTTPException(status_code=503, detail="upstream secret")

    return TestClient(app)


def check_standard_error(response, status, code):
    assert response.status_code == status
    body = response.json()
    assert body["success"] is False
    assert set(body["error"]) == ERROR_KEYS
    assert body["error"]["code"] == code
    assert body["error"]["correlation_id"] == response.headers[CORRELATION_ID_HEADER]
    assert "detail" not in body
    return body


def test_unknown_path_is_a_standard_404(settings):
    response = make_client(settings).get("/does-not-exist")
    check_standard_error(response, 404, "NOT_FOUND")


def test_wrong_method_is_a_standard_405_with_allow_header(settings):
    response = make_client(settings).post("/health")

    check_standard_error(response, 405, "METHOD_NOT_ALLOWED")
    assert "GET" in response.headers["allow"]


def test_validation_error_is_invalid_parameter_with_the_location(settings):
    response = make_client(settings).get("/_typed", params={"n": "abc"})

    body = check_standard_error(response, 400, "INVALID_PARAMETER")
    error = body["error"]["details"]["errors"][0]
    assert error["location"] == "query.n"
    assert isinstance(error["message"], str)


def test_other_4xx_framework_errors_keep_their_reason_in_details(settings):
    response = make_client(settings).get("/_bad_body")

    body = check_standard_error(response, 400, "INVALID_PARAMETER")
    assert body["error"]["details"] == {"reason": "bad body"}


def test_framework_5xx_errors_hide_their_text(settings):
    response = make_client(settings).get("/_framework_5xx")

    check_standard_error(response, 500, "INTERNAL_ERROR")
    assert "upstream secret" not in response.text
