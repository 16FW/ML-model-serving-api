"""Pydantic models that describe API responses (also shown in the OpenAPI docs)."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Result of the health check."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    uptime_seconds: float | None = None
    reason: str | None = None
    timestamp: str


class ModelDetail(BaseModel):
    """Static description of the served model."""

    name: str
    framework: str
    version: str
    input_shape: list[int]
    output_classes: int


class ApiDetail(BaseModel):
    """Version and endpoints of this API."""

    version: str
    endpoints: list[str]


class LimitsDetail(BaseModel):
    """Limits that clients must respect."""

    max_file_size_mb: int
    max_image_dimension: int
    timeout_seconds: int


class InfoResponse(BaseModel):
    """Response of the info endpoint."""

    model: ModelDetail
    api: ApiDetail
    limits: LimitsDetail


class ErrorBody(BaseModel):
    """Details of one error."""

    code: str
    message: str
    correlation_id: str
    timestamp: str
    details: dict = {}


class ErrorResponse(BaseModel):
    """Standard error response body."""

    success: bool = False
    error: ErrorBody
