import json
import logging

import pytest

from src.config import Settings
from src.logging_config import HANDLER_NAME, correlation_id_var, setup_logging


@pytest.fixture(autouse=True)
def restore_logging():
    root = logging.getLogger()
    level = root.level
    yield
    for handler in list(root.handlers):
        if handler.get_name() == HANDLER_NAME:
            root.removeHandler(handler)
    root.setLevel(level)


def make_settings(**overrides):
    values = {"log_format": "json", "log_level": "INFO", **overrides}
    return Settings(_env_file=None, **values)


def app_handlers():
    return [h for h in logging.getLogger().handlers if h.get_name() == HANDLER_NAME]


def read_json_lines(capsys):
    out = capsys.readouterr().out.strip()
    return [json.loads(line) for line in out.splitlines()]


def test_json_output_has_required_keys(capsys):
    setup_logging(make_settings())
    logging.getLogger("app.test").info("hello")
    (data,) = read_json_lines(capsys)
    assert {"timestamp", "level", "logger", "message", "correlation_id"} <= set(data)
    assert data["message"] == "hello"
    assert data["level"] == "INFO"


def test_correlation_id_default_and_set(capsys):
    setup_logging(make_settings())
    log = logging.getLogger("app.test")
    log.info("before")
    token = correlation_id_var.set("req-abc")
    try:
        log.info("during")
    finally:
        correlation_id_var.reset(token)
    before, during = read_json_lines(capsys)
    assert before["correlation_id"] == "-"
    assert during["correlation_id"] == "req-abc"


def test_exception_includes_stack_trace(capsys):
    setup_logging(make_settings())
    log = logging.getLogger("app.test")
    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("failed")
    (data,) = read_json_lines(capsys)
    assert data["level"] == "ERROR"
    assert "ValueError: boom" in data["stack_trace"]


def test_setup_twice_keeps_one_handler(capsys):
    settings = make_settings()
    setup_logging(settings)
    setup_logging(settings)
    assert len(app_handlers()) == 1
    logging.getLogger("app.test").info("once")
    assert len(read_json_lines(capsys)) == 1


def test_extra_fields_and_korean(capsys):
    setup_logging(make_settings())
    logging.getLogger("app.test").info("한글 메시지", extra={"latency_ms": 12})
    out = capsys.readouterr().out
    assert "한글 메시지" in out
    assert json.loads(out)["latency_ms"] == 12


def test_newline_in_message_stays_one_line(capsys):
    setup_logging(make_settings())
    logging.getLogger("app.test").info("a\nFAKE LOG LINE")
    assert len(capsys.readouterr().out.strip().splitlines()) == 1


def test_text_format(capsys):
    setup_logging(make_settings(log_format="text"))
    logging.getLogger("app.test").info("plain")
    out = capsys.readouterr().out
    assert "plain" in out
    assert "INFO" in out
    assert "[-]" in out


def test_log_level_is_applied(capsys):
    setup_logging(make_settings(log_level="WARNING"))
    log = logging.getLogger("app.test")
    log.info("hidden")
    log.warning("shown")
    lines = read_json_lines(capsys)
    assert [line["message"] for line in lines] == ["shown"]
