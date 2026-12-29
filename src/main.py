"""FastAPI application: app factory, request middleware, error handlers and routes."""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, FastAPI, Request, Response

from src.body_limit import BodySizeLimitMiddleware, keep_uploads_in_memory
from src.config import Settings, get_settings
from src.errors import ERROR_STATUS, RETRY_AFTER_CODES, AppError, ErrorCode
from src.logging_config import correlation_id_var, setup_logging
from src.model_loader import ModelService
from src.schemas import HealthResponse, InfoResponse

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
CORRELATION_ID_HEADER = "X-Correlation-ID"
LOADING_REASON = "Model is loading"
API_VERSION = "1.0.0"
ENDPOINTS = ["POST /predict", "GET /health", "GET /info"]
VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
GUARDED_PATHS = ("/predict",)

router = APIRouter()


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


def retry_after_headers(settings: Settings) -> dict:
    """Return the ``Retry-After`` header used by every 503 response."""
    return {"Retry-After": str(settings.retry_after_seconds)}


def error_response(settings: Settings, code: ErrorCode, message: str, details: dict) -> Response:
    """Build the standard JSON error response.

    This is the only place that decides the shape of an error body, so a spec
    change to the format touches a single function.

    Args:
        settings: Application settings.
        code: Error code that determines the HTTP status.
        message: Human-readable description for the client.
        details: Extra fields, such as which parameter was invalid; may be empty.

    Returns:
        A JSON response with the status of ``code`` and, for retryable codes,
        a ``Retry-After`` header.
    """
    headers = retry_after_headers(settings) if code in RETRY_AFTER_CODES else None
    content = {
        "success": False,
        "error": {
            "code": code.value,
            "message": message,
            "correlation_id": correlation_id_var.get(),
            "timestamp": utc_timestamp(),
            "details": details,
        },
    }
    return json_response(settings, content, ERROR_STATUS[code], headers)


async def handle_app_error(request: Request, exc: AppError) -> Response:
    """Render an ``AppError`` as the standard JSON error body."""
    if exc.status_code < 500:
        logger.warning("Request rejected: %s", exc.code.value)
    return error_response(request.app.state.settings, exc.code, str(exc), exc.details)


async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give each request a correlation ID, log it, and turn unexpected errors into a 500.

    A client may send its own ``X-Request-ID``; it is used only if it is short
    and made of safe characters, so it cannot pollute the logs. Unexpected
    errors are handled here rather than in a global exception handler because
    that handler runs outside the middleware, after the ID has been cleared.
    """
    incoming = request.headers.get(REQUEST_ID_HEADER, "")
    request_id = incoming if VALID_REQUEST_ID.fullmatch(incoming) else str(uuid.uuid4())
    token = correlation_id_var.set(request_id)
    started = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled error on %s %s", request.method, request.url.path)
            response = error_response(
                request.app.state.settings, ErrorCode.INTERNAL_ERROR, "Internal server error.", {}
            )
        response.headers[CORRELATION_ID_HEADER] = request_id
        logger.info(
            "%s %s -> %d in %.1f ms",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response
    finally:
        correlation_id_var.reset(token)


def get_service(request: Request) -> ModelService:
    """Return the model service stored on the application."""
    return request.app.state.service


@router.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
    responses={503: {"model": HealthResponse}},
)
async def health(request: Request, service: ModelService = Depends(get_service)) -> Response:
    """Report whether the model is loaded and ready to serve."""
    settings = request.app.state.settings
    if service.is_ready:
        uptime = time.monotonic() - request.app.state.started_at
        return json_response(
            settings,
            {
                "status": "healthy",
                "model_loaded": True,
                "model_name": settings.model_name,
                "uptime_seconds": round(uptime, 1),
                "timestamp": utc_timestamp(),
            },
        )

    reason = LOADING_REASON if service.state == "loading" else service.failure_reason
    return json_response(
        settings,
        {
            "status": "unhealthy",
            "model_loaded": False,
            "reason": reason,
            "timestamp": utc_timestamp(),
        },
        status_code=503,
        headers=retry_after_headers(settings),
    )


@router.get("/info", response_model=InfoResponse)
async def info(request: Request, service: ModelService = Depends(get_service)) -> Response:
    """Describe the served model and the API limits; independent of readiness."""
    settings = request.app.state.settings
    model = service.info()
    return json_response(
        settings,
        {
            "model": {
                key: model[key]
                for key in ("name", "framework", "version", "input_shape", "output_classes")
            },
            "api": {"version": API_VERSION, "endpoints": ENDPOINTS},
            "limits": {
                "max_file_size_mb": settings.max_file_size_mb,
                "max_image_dimension": settings.max_image_dimension,
                "timeout_seconds": settings.request_timeout_seconds,
            },
        },
    )


def create_app(
    settings: Settings | None = None,
    service: ModelService | None = None,
    load_model: bool = True,
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Application settings; defaults to the cached environment settings.
        service: Model service to use; tests inject one built with a fake model.
        load_model: Whether to load the model in the background on startup.

    Returns:
        The configured application.
    """
    settings = settings or get_settings()
    service = service or ModelService(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings)
        if load_model:
            # A worker thread keeps the server responsive: /health answers 503 while loading.
            app.state.load_task = asyncio.create_task(asyncio.to_thread(service.load))
        yield

    app = FastAPI(title="ML Model Serving API", lifespan=lifespan)
    app.state.settings = settings
    app.state.service = service
    app.state.started_at = time.monotonic()

    def file_too_large() -> Response:
        return error_response(
            settings,
            ErrorCode.FILE_TOO_LARGE,
            f"File exceeds the {settings.max_file_size_mb} MB limit.",
            {"max_file_size_mb": settings.max_file_size_mb},
        )

    keep_uploads_in_memory(settings.max_body_bytes)
    # Added first, so it runs inside request_context and 413s carry a correlation ID.
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_body_bytes=settings.max_body_bytes,
        paths=GUARDED_PATHS,
        reject=file_too_large,
    )
    app.middleware("http")(request_context)
    app.add_exception_handler(AppError, handle_app_error)
    app.include_router(router)
    return app


app = create_app()
