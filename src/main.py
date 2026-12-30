"""FastAPI application: app factory, request middleware, error handlers and routes."""

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.body_limit import BodySizeLimitMiddleware, keep_uploads_in_memory
from src.concurrency import PredictionGate
from src.config import Settings, get_settings
from src.dependencies import get_service, not_ready_reason
from src.errors import ERROR_STATUS, AppError, ErrorCode
from src.logging_config import correlation_id_var, setup_logging
from src.model_loader import ModelService
from src.predict import router as predict_router
from src.responses import error_response, json_response, retry_after_headers, utc_timestamp
from src.schemas import ApiDetail, HealthResponse, InfoResponse, LimitsDetail, ModelDetail

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
CORRELATION_ID_HEADER = "X-Correlation-ID"
RESPONSE_TIME_HEADER = "X-Response-Time"
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-XSS-Protection": "1; mode=block",
}
API_VERSION = "1.0.0"
ENDPOINTS = ["/predict", "/health", "/info"]
VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
GUARDED_PATHS = ("/predict",)
SHUTDOWN_LOAD_WAIT_SECONDS = 5.0

# Client mistakes are WARNING and server faults are ERROR, except that being
# busy, not ready or timing out are expected under load and stay WARNING.
LOG_LEVEL_OVERRIDES = {
    ErrorCode.SERVER_BUSY: logging.WARNING,
    ErrorCode.MODEL_NOT_READY: logging.WARNING,
    ErrorCode.TIMEOUT: logging.WARNING,
}

router = APIRouter()


def log_level_for(code: ErrorCode) -> int:
    """Return the log level used when a request fails with ``code``."""
    default = logging.WARNING if ERROR_STATUS[code] < 500 else logging.ERROR
    return LOG_LEVEL_OVERRIDES.get(code, default)


async def handle_app_error(request: Request, exc: AppError) -> Response:
    """Render an ``AppError`` as the standard JSON error body and log it."""
    logger.log(log_level_for(exc.code), "Request failed: %s (%s)", exc.code.value, exc.message)
    return error_response(request.app.state.settings, exc.code, str(exc), exc.details)


async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> Response:
    """Render framework HTTP errors (404, 405, unreadable bodies) in the standard format.

    A 404 becomes ``NOT_FOUND`` and a 405 ``METHOD_NOT_ALLOWED`` (keeping its
    ``Allow`` header). Any other 4xx, such as a malformed multipart body,
    becomes ``INVALID_PARAMETER`` with the reason in ``details``. A 5xx never
    exposes the framework's text and becomes ``INTERNAL_ERROR``.
    """
    settings = request.app.state.settings
    logger.warning("HTTP %d on %s %s", exc.status_code, request.method, request.url.path)
    if exc.status_code == 404:
        code, message, details = ErrorCode.NOT_FOUND, "The requested resource was not found.", {}
    elif exc.status_code == 405:
        code, message, details = (
            ErrorCode.METHOD_NOT_ALLOWED,
            "This method is not allowed for the requested resource.",
            {},
        )
    elif exc.status_code < 500:
        code, message = ErrorCode.INVALID_PARAMETER, "The request could not be understood."
        details = {"reason": str(exc.detail)}
    else:
        code, message, details = ErrorCode.INTERNAL_ERROR, "Internal server error.", {}
    return error_response(settings, code, message, details, headers=dict(exc.headers or {}))


async def handle_validation_error(request: Request, exc: RequestValidationError) -> Response:
    """Render FastAPI request validation errors as ``INVALID_PARAMETER``."""
    errors = [
        {"location": ".".join(str(part) for part in error["loc"]), "message": error["msg"]}
        for error in exc.errors()
    ]
    return error_response(
        request.app.state.settings,
        ErrorCode.INVALID_PARAMETER,
        "Request validation failed.",
        {"errors": errors},
    )


async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give each request a correlation ID, standard headers and a log line.

    A client may send its own ``X-Request-ID``; it is used only if it is short
    and made of safe characters, so it cannot pollute the logs. Unexpected
    errors are handled here rather than in a global exception handler because
    that handler runs outside the middleware, after the ID has been cleared.
    Every response, including errors, gets the correlation ID, the response
    time and the security headers.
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
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers[CORRELATION_ID_HEADER] = request_id
        response.headers[RESPONSE_TIME_HEADER] = f"{elapsed_ms:.0f}ms"
        response.headers.update(SECURITY_HEADERS)
        logger.info(
            "%s %s -> %d in %.1f ms",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response
    finally:
        correlation_id_var.reset(token)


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
        body = HealthResponse(
            status="healthy",
            model_loaded=True,
            model_name=settings.model_name,
            uptime_seconds=round(uptime, 1),
            timestamp=utc_timestamp(),
        )
        return json_response(settings, body.model_dump(exclude_none=True))

    reason = not_ready_reason(service)
    body = HealthResponse(
        status="unhealthy", model_loaded=False, reason=reason, timestamp=utc_timestamp()
    )
    return json_response(
        settings,
        body.model_dump(exclude_none=True),
        status_code=503,
        headers=retry_after_headers(settings),
    )


@router.get("/info", response_model=InfoResponse)
async def info(request: Request, service: ModelService = Depends(get_service)) -> Response:
    """Describe the served model and the API limits; independent of readiness."""
    settings = request.app.state.settings
    model = service.info()
    body = InfoResponse(
        model=ModelDetail(**{name: model[name] for name in ModelDetail.model_fields}),
        api=ApiDetail(version=API_VERSION, endpoints=ENDPOINTS),
        limits=LimitsDetail(
            max_file_size_mb=settings.max_file_size_mb,
            max_image_dimension=settings.max_image_dimension,
            timeout_seconds=settings.request_timeout_seconds,
        ),
    )
    return json_response(settings, body.model_dump())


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
        # Restart the uptime clock so it matches the time the server has been serving.
        app.state.started_at = time.monotonic()
        setup_logging(settings)
        load_task = None
        if load_model:
            # A worker thread keeps the server responsive: /health answers 503 while loading.
            load_task = asyncio.create_task(asyncio.to_thread(service.load))
            app.state.load_task = load_task
        yield
        if load_task is not None and not load_task.done():
            # A running thread cannot be stopped, so wait briefly and then abandon it.
            try:
                await asyncio.wait_for(asyncio.shield(load_task), SHUTDOWN_LOAD_WAIT_SECONDS)
            except TimeoutError:
                load_task.cancel()
                logger.warning("Model loading did not finish before shutdown; abandoning it")

    app = FastAPI(title="ML Model Serving API", lifespan=lifespan)
    app.state.settings = settings
    app.state.service = service
    app.state.gate = PredictionGate(settings.max_concurrent_predictions)
    app.state.started_at = time.monotonic()  # fallback when the lifespan does not run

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
    app.add_exception_handler(StarletteHTTPException, handle_http_exception)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.include_router(router)
    app.include_router(predict_router)
    return app


app = create_app()
