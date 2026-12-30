"""Application settings loaded from environment variables and ``.env``."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Room for multipart boundaries and small form fields such as ``top_k``.
MULTIPART_OVERHEAD_BYTES = 64 * 1024


class Settings(BaseSettings):
    """Runtime configuration for the model serving API.

    Values are read from environment variables first, then from ``.env``,
    and finally from the defaults below. Invalid values fail at startup.

    Attributes:
        environment: Deployment environment, ``development`` or ``production``.
        host: Interface the server binds to. Defaults to localhost.
        port: TCP port the server listens on.
        model_name: Which classification model to load.
        max_file_size_mb: Maximum upload size in megabytes (capped at 10).
        max_image_dimension: Maximum image width or height in pixels.
        request_timeout_seconds: Per-request time limit in seconds (capped at 30).
        queue_wait_timeout_seconds: Longest wait for a free prediction slot, in seconds.
        top_k_default: Number of predictions returned when ``top_k`` is omitted.
        top_k_max: Largest ``top_k`` a client may request.
        max_concurrent_predictions: Maximum predictions running at the same time.
        torch_num_threads: PyTorch intra-op threads, or ``None`` for the default.
        retry_after_seconds: Value of the ``Retry-After`` header on 503 responses.
        busy_retry_after_seconds: ``Retry-After`` value for ``SERVER_BUSY``.
        log_level: Minimum log level.
        log_format: ``json`` for structured logs, ``text`` for human-readable logs.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        protected_namespaces=(),
        env_ignore_empty=True,
    )

    environment: Literal["development", "production"] = "development"
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)

    model_name: Literal["mobilenet_v2", "resnet50"] = "mobilenet_v2"

    max_file_size_mb: int = Field(10, ge=1, le=10)
    max_image_dimension: int = Field(4096, ge=1, le=10000)
    request_timeout_seconds: int = Field(30, ge=1, le=30)
    queue_wait_timeout_seconds: float = Field(5.0, gt=0)

    top_k_default: int = Field(5, ge=1, le=10)
    top_k_max: int = Field(10, ge=1, le=10)

    max_concurrent_predictions: int = Field(1, ge=1)
    torch_num_threads: int | None = Field(None, ge=1)
    retry_after_seconds: int = Field(60, ge=1)
    busy_retry_after_seconds: int = Field(5, ge=1)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    @property
    def max_file_size_bytes(self) -> int:
        """Return the upload size limit in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def max_body_bytes(self) -> int:
        """Return the request body limit: the file limit plus room for multipart framing."""
        return self.max_file_size_bytes + MULTIPART_OVERHEAD_BYTES

    @model_validator(mode="after")
    def check_top_k(self) -> "Settings":
        """Ensure the default ``top_k`` does not exceed the maximum.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If ``top_k_default`` is greater than ``top_k_max``.
        """
        if self.top_k_default > self.top_k_max:
            raise ValueError("TOP_K_DEFAULT must be <= TOP_K_MAX")
        return self

    @model_validator(mode="after")
    def check_queue_wait(self) -> "Settings":
        """Ensure waiting for a slot cannot outlast the whole request time limit.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If the queue wait is longer than the request timeout.
        """
        if self.queue_wait_timeout_seconds > self.request_timeout_seconds:
            raise ValueError("QUEUE_WAIT_TIMEOUT_SECONDS must be <= REQUEST_TIMEOUT_SECONDS")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings.

    Returns:
        The process-wide ``Settings`` instance, created on first call.
    """
    return Settings()
