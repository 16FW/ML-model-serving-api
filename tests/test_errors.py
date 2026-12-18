from src.errors import ERROR_STATUS, AppError, ErrorCode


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
