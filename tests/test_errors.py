import pytest

from src.errors import ERROR_STATUS, RETRY_AFTER_CODES, AppError, ErrorCode


def test_every_error_code_has_a_status():
    assert set(ERROR_STATUS) == set(ErrorCode)


def test_statuses_are_error_statuses():
    assert all(400 <= status <= 599 for status in ERROR_STATUS.values())


def test_app_error_carries_code_and_status():
    err = AppError(ErrorCode.EMPTY_FILE, "file is empty", {"field": "file"})
    assert err.status_code == 400
    assert err.code == ErrorCode.EMPTY_FILE
    assert err.details == {"field": "file"}
    assert str(err) == "file is empty"


@pytest.mark.parametrize(
    "code,status",
    [
        (ErrorCode.MISSING_FILE, 400),
        (ErrorCode.EMPTY_FILE, 400),
        (ErrorCode.FILE_TOO_LARGE, 413),
        (ErrorCode.UNSUPPORTED_MEDIA_TYPE, 415),
        (ErrorCode.INVALID_IMAGE_FORMAT, 400),
        (ErrorCode.IMAGE_DIMENSIONS_TOO_LARGE, 400),
        (ErrorCode.INVALID_PARAMETER, 400),
        (ErrorCode.NOT_FOUND, 404),
        (ErrorCode.METHOD_NOT_ALLOWED, 405),
        (ErrorCode.MODEL_NOT_READY, 503),
        (ErrorCode.SERVER_BUSY, 503),
        (ErrorCode.TIMEOUT, 504),
        (ErrorCode.MODEL_ERROR, 500),
        (ErrorCode.OUT_OF_MEMORY, 503),
        (ErrorCode.INTERNAL_ERROR, 500),
    ],
)
def test_status_matches_design(code, status):
    assert ERROR_STATUS[code] == status


def test_code_value_equals_name():
    assert all(code.value == code.name for code in ErrorCode)


def test_retry_after_codes_are_503():
    assert all(ERROR_STATUS[code] == 503 for code in RETRY_AFTER_CODES)


def test_invalid_parameter_carries_parameter_name():
    err = AppError(
        ErrorCode.INVALID_PARAMETER,
        "top_k is out of range",
        {"parameter": "top_k", "min": 1, "max": 10, "actual": 11},
    )
    assert err.status_code == 400
    assert err.details["parameter"] == "top_k"


def test_every_503_carries_retry_after():
    codes_503 = {code for code in ErrorCode if AppError(code, "x").status_code == 503}
    assert codes_503 == RETRY_AFTER_CODES
