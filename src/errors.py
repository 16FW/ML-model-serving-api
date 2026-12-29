"""Application error codes and the exception raised for API errors."""

from enum import Enum


class ErrorCode(str, Enum):
    """Machine-readable error codes returned in API error responses."""

    MISSING_FILE = "MISSING_FILE"
    EMPTY_FILE = "EMPTY_FILE"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    UNSUPPORTED_MEDIA_TYPE = "UNSUPPORTED_MEDIA_TYPE"
    INVALID_IMAGE_FORMAT = "INVALID_IMAGE_FORMAT"
    IMAGE_DIMENSIONS_TOO_LARGE = "IMAGE_DIMENSIONS_TOO_LARGE"
    INVALID_PARAMETER = "INVALID_PARAMETER"
    NOT_FOUND = "NOT_FOUND"
    METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
    MODEL_NOT_READY = "MODEL_NOT_READY"
    SERVER_BUSY = "SERVER_BUSY"
    TIMEOUT = "TIMEOUT"
    MODEL_ERROR = "MODEL_ERROR"
    OUT_OF_MEMORY = "OUT_OF_MEMORY"
    INTERNAL_ERROR = "INTERNAL_ERROR"


ERROR_STATUS: dict[ErrorCode, int] = {
    ErrorCode.MISSING_FILE: 400,
    ErrorCode.EMPTY_FILE: 400,
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.UNSUPPORTED_MEDIA_TYPE: 415,
    ErrorCode.INVALID_IMAGE_FORMAT: 400,
    ErrorCode.IMAGE_DIMENSIONS_TOO_LARGE: 400,
    ErrorCode.INVALID_PARAMETER: 400,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.METHOD_NOT_ALLOWED: 405,
    ErrorCode.MODEL_NOT_READY: 503,
    ErrorCode.SERVER_BUSY: 503,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.MODEL_ERROR: 500,
    ErrorCode.OUT_OF_MEMORY: 503,
    ErrorCode.INTERNAL_ERROR: 500,
}

RETRY_AFTER_CODES = frozenset(
    {ErrorCode.MODEL_NOT_READY, ErrorCode.SERVER_BUSY, ErrorCode.OUT_OF_MEMORY}
)


class AppError(Exception):
    """Exception that carries an error code and is rendered as a JSON error."""

    def __init__(self, code: ErrorCode, message: str, details: dict | None = None) -> None:
        """Create an application error.

        Args:
            code: Error code that determines the HTTP status.
            message: Human-readable description of the problem.
            details: Optional extra fields to include in the response.
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.status_code = ERROR_STATUS[code]
