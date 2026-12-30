"""Helpers that build JSON responses in the API's standard format."""

import json
from datetime import UTC, datetime

from starlette.responses import Response

from src.config import Settings
from src.errors import ERROR_STATUS, RETRY_AFTER_CODES, ErrorCode
from src.logging_config import correlation_id_var
from src.schemas import ErrorBody, ErrorResponse


def utc_timestamp() -> str:
    """Return the current UTC time as an ISO 8601 string with millisecond precision."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def json_response(
    settings: Settings, content: dict, status_code: int = 200, headers: dict | None = None
) -> Response:
    """Serialize ``content`` as JSON, indented in development and compact otherwise.

    Args:
        settings: Application settings; ``environment`` selects the style.
        content: JSON-serializable body.
        status_code: HTTP status of the response.
        headers: Extra response headers.

    Returns:
        A JSON response.
    """
    if settings.environment == "development":
        body = json.dumps(content, indent=2)
    else:
        body = json.dumps(content, separators=(",", ":"))
    return Response(
        content=body, status_code=status_code, headers=headers, media_type="application/json"
    )


def retry_after_headers(settings: Settings, code: ErrorCode | None = None) -> dict:
    """Return the ``Retry-After`` header for a 503 response.

    ``SERVER_BUSY`` clears within seconds as slots free up, so it gets a short
    value; the other retryable errors use the longer, spec-based default.
    """
    seconds = (
        settings.busy_retry_after_seconds
        if code == ErrorCode.SERVER_BUSY
        else settings.retry_after_seconds
    )
    return {"Retry-After": str(seconds)}


def error_response(
    settings: Settings,
    code: ErrorCode,
    message: str,
    details: dict,
    headers: dict | None = None,
) -> Response:
    """Build the standard JSON error response.

    This is the only place that decides the shape of an error body, so a spec
    change to the format touches a single function.

    Args:
        settings: Application settings.
        code: Error code that determines the HTTP status.
        message: Human-readable description for the client.
        details: Extra fields, such as which parameter was invalid; may be empty.
        headers: Extra response headers, for example ``Allow`` on a 405.

    Returns:
        A JSON response with the status of ``code`` and, for retryable codes,
        a ``Retry-After`` header.
    """
    merged = retry_after_headers(settings, code) if code in RETRY_AFTER_CODES else {}
    merged.update(headers or {})
    body = ErrorResponse(
        error=ErrorBody(
            code=code.value,
            message=message,
            correlation_id=correlation_id_var.get(),
            timestamp=utc_timestamp(),
            details=details,
        )
    )
    return json_response(settings, body.model_dump(), ERROR_STATUS[code], merged or None)
