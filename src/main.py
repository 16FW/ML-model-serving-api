"""FastAPI application: app factory, request middleware, error handlers and routes."""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse

from src.config import Settings, get_settings
from src.errors import ERROR_STATUS, RETRY_AFTER_CODES, AppError, ErrorCode
from src.logging_config import correlation_id_var, setup_logging
from src.model_loader import ModelService
from src.schemas import HealthResponse, ModelInfo

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
LOADING_REASON = "Model is loading"

router = APIRouter()


def error_response(
    code: ErrorCode, message: str, details: dict, retry_after_seconds: int
) -> JSONResponse:
    """Build the standard JSON error response.

    This is the only place that decides the shape of an error body, so a spec
    change to the format touches a single function.

    Args:
        code: Error code that determines the HTTP status.
        message: Human-readable description for the client.
        details: Optional extra fields, such as which parameter was invalid.
        retry_after_seconds: Value of ``Retry-After`` for retryable codes.

    Returns:
        A JSON response with the status of ``code`` and, for retryable codes,
        a ``Retry-After`` header.
    """
    headers = {"Retry-After": str(retry_after_seconds)} if code in RETRY_AFTER_CODES else None
    return JSONResponse(
        status_code=ERROR_STATUS[code],
        content={"error": {"code": code.value, "message": message, "details": details}},
        headers=headers,
    )


async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
    """Render an ``AppError`` as the standard JSON error body."""
    if exc.status_code < 500:
        logger.warning("Request rejected: %s", exc.code.value)
    retry_after = request.app.state.settings.retry_after_seconds
    return error_response(exc.code, str(exc), exc.details, retry_after)


async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give each request an ID, log it, and turn unexpected errors into a 500.

    Unexpected errors are handled here rather than in a global exception
    handler because that handler runs outside the middleware, after the request
    ID has already been cleared.
    """
    request_id = uuid.uuid4().hex
    token = correlation_id_var.set(request_id)
    started = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled error on %s %s", request.method, request.url.path)
            retry_after = request.app.state.settings.retry_after_seconds
            response = error_response(
                ErrorCode.INTERNAL_ERROR, "Internal server error.", {}, retry_after
            )
        response.headers[REQUEST_ID_HEADER] = request_id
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
    responses={503: {"model": HealthResponse}},
)
async def health(request: Request, service: ModelService = Depends(get_service)) -> JSONResponse:
    """Report whether the model is loaded and ready to serve."""
    if service.is_ready:
        return JSONResponse({"status": "healthy"})

    headers = None
    if service.state == "loading":
        reason = LOADING_REASON
        headers = {"Retry-After": str(request.app.state.settings.retry_after_seconds)}
    else:
        reason = service.failure_reason
    return JSONResponse(
        status_code=503,
        content={"status": "unhealthy", "reason": reason},
        headers=headers,
    )


@router.get("/info", response_model=ModelInfo)
async def info(service: ModelService = Depends(get_service)) -> dict:
    """Describe the served model; the answer does not depend on readiness."""
    return service.info()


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
    app.middleware("http")(request_context)
    app.add_exception_handler(AppError, handle_app_error)
    app.include_router(router)
    return app


app = create_app()
