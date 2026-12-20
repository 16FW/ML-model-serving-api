from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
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

    top_k_default: int = Field(5, ge=1, le=10)
    top_k_max: int = Field(10, ge=1, le=10)

    max_concurrent_predictions: int = Field(1, ge=1)
    torch_num_threads: int | None = Field(None, ge=1)
    retry_after_seconds: int = Field(60, ge=1)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @model_validator(mode="after")
    def check_top_k(self) -> "Settings":
        if self.top_k_default > self.top_k_max:
            raise ValueError("TOP_K_DEFAULT must be <= TOP_K_MAX")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
