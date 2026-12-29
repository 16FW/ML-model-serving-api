import pytest
from pydantic import ValidationError

from src.config import MULTIPART_OVERHEAD_BYTES, Settings


def test_queue_wait_defaults_to_five_seconds():
    assert Settings(_env_file=None).queue_wait_timeout_seconds == 5.0


def test_queue_wait_can_be_set_from_the_environment(monkeypatch):
    monkeypatch.setenv("QUEUE_WAIT_TIMEOUT_SECONDS", "2.5")
    assert Settings(_env_file=None).queue_wait_timeout_seconds == 2.5


@pytest.mark.parametrize("value", [0, -1])
def test_queue_wait_must_be_positive(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, queue_wait_timeout_seconds=value)


def test_queue_wait_cannot_exceed_the_request_timeout():
    with pytest.raises(ValidationError, match="QUEUE_WAIT_TIMEOUT_SECONDS"):
        Settings(_env_file=None, request_timeout_seconds=5, queue_wait_timeout_seconds=10)


def test_queue_wait_may_equal_the_request_timeout():
    settings = Settings(_env_file=None, request_timeout_seconds=5, queue_wait_timeout_seconds=5)
    assert settings.queue_wait_timeout_seconds == 5


def test_body_limit_is_the_file_limit_plus_multipart_overhead():
    settings = Settings(_env_file=None, max_file_size_mb=1)
    assert settings.max_body_bytes == 1024 * 1024 + MULTIPART_OVERHEAD_BYTES
