"""Pydantic models that describe API responses (also shown in the OpenAPI docs)."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Result of the health check."""

    status: str
    reason: str | None = None


class ModelInfo(BaseModel):
    """Static description of the served model."""

    name: str
    framework: str
    version: str
    weights: str
    input_shape: list[int]
    output_classes: int


class ErrorBody(BaseModel):
    """Details of one error."""

    code: str
    message: str
    details: dict = {}


class ErrorResponse(BaseModel):
    """Standard error response body."""

    error: ErrorBody
