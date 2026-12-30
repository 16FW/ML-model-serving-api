"""Pydantic models that describe API responses.

Responses are built from these models, so this file is the single place that
defines their fields. Unknown fields are rejected, which turns a typo in a
field name into an immediate error instead of a silently different response.
"""

from pydantic import BaseModel, ConfigDict


class ResponseModel(BaseModel):
    """Base class for response bodies that rejects undeclared fields."""

    model_config = ConfigDict(extra="forbid")


class HealthResponse(ResponseModel):
    """Result of the health check."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    uptime_seconds: float | None = None
    reason: str | None = None
    timestamp: str


class ModelDetail(ResponseModel):
    """Static description of the served model."""

    name: str
    framework: str
    version: str
    input_shape: list[int]
    output_classes: int


class ApiDetail(ResponseModel):
    """Version and endpoints of this API."""

    version: str
    endpoints: list[str]


class LimitsDetail(ResponseModel):
    """Limits that clients must respect."""

    max_file_size_mb: int
    max_image_dimension: int
    timeout_seconds: int


class InfoResponse(ResponseModel):
    """Response of the info endpoint."""

    model: ModelDetail
    api: ApiDetail
    limits: LimitsDetail


class ErrorBody(ResponseModel):
    """Details of one error."""

    code: str
    message: str
    correlation_id: str
    timestamp: str
    details: dict = {}


class ErrorResponse(ResponseModel):
    """Standard error response body."""

    success: bool = False
    error: ErrorBody


class Prediction(ResponseModel):
    """One predicted class."""

    rank: int
    class_name: str
    confidence: float


class PredictResponse(ResponseModel):
    """Response of the predict endpoint."""

    success: bool = True
    predictions: list[Prediction]
    latency_ms: int
    timestamp: str
