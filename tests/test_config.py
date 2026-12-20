import pytest
from pydantic import ValidationError

from src.config import Settings, get_settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_settings():
    return Settings(_env_file=None)


def test_defaults():
    s = make_settings()
    assert s.environment == "development"
    assert s.host == "127.0.0.1"
    assert s.port == 8000
    assert s.model_name == "mobilenet_v2"
    assert s.max_file_size_mb == 10
    assert s.max_file_size_bytes == 10 * 1024 * 1024
    assert s.max_image_dimension == 4096
    assert s.request_timeout_seconds == 30
    assert s.top_k_default == 5
    assert s.top_k_max == 10
    assert s.max_concurrent_predictions == 1
    assert s.torch_num_threads is None
    assert s.retry_after_seconds == 60
    assert s.log_level == "INFO"
    assert s.log_format == "json"


def test_env_override(monkeypatch):
    monkeypatch.setenv("PORT", "9000")
    monkeypatch.setenv("MODEL_NAME", "resnet50")
    s = make_settings()
    assert s.port == 9000
    assert s.model_name == "resnet50"


@pytest.mark.parametrize(
    "name,value",
    [
        ("PORT", "abc"),
        ("PORT", "0"),
        ("PORT", "70000"),
        ("MAX_FILE_SIZE_MB", "-1"),
        ("MAX_FILE_SIZE_MB", "11"),
        ("MAX_IMAGE_DIMENSION", "0"),
        ("MAX_IMAGE_DIMENSION", "10001"),
        ("REQUEST_TIMEOUT_SECONDS", "0"),
        ("REQUEST_TIMEOUT_SECONDS", "31"),
        ("MAX_CONCURRENT_PREDICTIONS", "0"),
        ("TORCH_NUM_THREADS", "0"),
        ("MODEL_NAME", "vgg16"),
        ("LOG_FORMAT", "xml"),
        ("LOG_LEVEL", "VERBOSE"),
        ("ENVIRONMENT", "staging"),
        ("TOP_K_MAX", "11"),
    ],
)
def test_invalid_values_raise(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        make_settings()


@pytest.mark.parametrize(
    "name,value",
    [
        ("PORT", "1"),
        ("PORT", "65535"),
        ("TOP_K_DEFAULT", "1"),
        ("TOP_K_MAX", "10"),
        ("MAX_IMAGE_DIMENSION", "10000"),
        ("MAX_FILE_SIZE_MB", "10"),
        ("REQUEST_TIMEOUT_SECONDS", "30"),
    ],
)
def test_boundary_values_are_accepted(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    make_settings()


def test_top_k_default_must_not_exceed_max(monkeypatch):
    monkeypatch.setenv("TOP_K_DEFAULT", "8")
    monkeypatch.setenv("TOP_K_MAX", "3")
    with pytest.raises(ValidationError):
        make_settings()


def test_get_settings_is_cached():
    assert get_settings() is get_settings()


def test_empty_env_var_is_treated_as_unset(monkeypatch):
    monkeypatch.setenv("TORCH_NUM_THREADS", "")
    s = make_settings()
    assert s.torch_num_threads is None
