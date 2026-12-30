"""The ``/predict`` endpoint: validation, bounded concurrency and a request deadline."""

import asyncio
import logging
import re
import time

from fastapi import APIRouter, Depends, File, Form, Request, Response, UploadFile

from src.concurrency import PredictionGate
from src.config import Settings
from src.dependencies import get_gate, get_service, not_ready_reason
from src.errors import AppError, ErrorCode
from src.model_loader import OOM_ERRORS, ModelService
from src.preprocessing import decode_image, image_to_tensor
from src.responses import json_response, utc_timestamp
from src.schemas import ErrorResponse, Prediction, PredictResponse

logger = logging.getLogger(__name__)

router = APIRouter()

MULTIPART = "multipart/form-data"
CONFIDENCE_DIGITS = 4
INTEGER = re.compile(r"[+-]?[0-9]+")


def require_multipart(request: Request) -> None:
    """Reject requests whose body is not a multipart form.

    Args:
        request: The incoming request.

    Raises:
        AppError: ``UNSUPPORTED_MEDIA_TYPE`` for any other content type.
    """
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith(MULTIPART):
        raise AppError(
            ErrorCode.UNSUPPORTED_MEDIA_TYPE,
            f"Content-Type must be {MULTIPART}.",
            {"expected": MULTIPART, "actual": content_type[:100] or None},
        )


def parse_top_k(raw: str | None, settings: Settings) -> int:
    """Validate the ``top_k`` form field.

    The field is read as text so that a missing value, a non-number and an
    out-of-range number can each get their own error, instead of FastAPI's
    generic validation error.

    Args:
        raw: The field as sent, or ``None`` if it was omitted.
        settings: Application settings with the default and the maximum.

    Returns:
        The number of predictions to return.

    Raises:
        AppError: ``INVALID_PARAMETER`` if the value is not an integer in range.
    """
    if raw is None:
        return settings.top_k_default
    text = raw.strip()
    try:
        if not INTEGER.fullmatch(text):
            raise ValueError(text)
        value = int(text)
    except ValueError as exc:
        raise AppError(
            ErrorCode.INVALID_PARAMETER,
            "top_k must be an integer.",
            {"parameter": "top_k", "reason": "not an integer", "actual": raw[:50]},
        ) from exc
    if not 1 <= value <= settings.top_k_max:
        raise AppError(
            ErrorCode.INVALID_PARAMETER,
            f"top_k must be between 1 and {settings.top_k_max}.",
            {"parameter": "top_k", "min": 1, "max": settings.top_k_max, "actual": value},
        )
    return value


def check_size(upload: UploadFile, settings: Settings) -> None:
    """Reject an empty file or one over the size limit, without reading it.

    Args:
        upload: The uploaded file; its size is known once the body is parsed.
        settings: Application settings with the size limit.

    Raises:
        AppError: ``EMPTY_FILE`` or ``FILE_TOO_LARGE``.
    """
    size = upload.size or 0
    if size > settings.max_file_size_bytes:
        raise AppError(
            ErrorCode.FILE_TOO_LARGE,
            f"File exceeds the {settings.max_file_size_mb} MB limit.",
            {"max_file_size_mb": settings.max_file_size_mb, "actual_bytes": size},
        )
    if size == 0:
        raise AppError(ErrorCode.EMPTY_FILE, "The uploaded file is empty.", {"parameter": "file"})


def classify(data: bytes, top_k: int, service: ModelService, settings: Settings) -> list[dict]:
    """Decode, preprocess and classify one image (runs in a worker thread)."""
    image = decode_image(data, settings)
    tensor = image_to_tensor(image, service.transform)
    return service.predict(tensor, top_k)


async def process_upload(
    upload: UploadFile, top_k: int, service: ModelService, settings: Settings
) -> list[dict]:
    """Read the upload and classify it; the whole body of work holds one slot."""
    data = await upload.read()
    return await asyncio.to_thread(classify, data, top_k, service, settings)


@router.post(
    "/predict",
    response_model=PredictResponse,
    responses={status: {"model": ErrorResponse} for status in (400, 413, 415, 503, 504)},
)
async def predict(
    request: Request,
    file: UploadFile | None = File(None),
    top_k: str | None = Form(None),
    service: ModelService = Depends(get_service),
    gate: PredictionGate = Depends(get_gate),
) -> Response:
    """Classify one uploaded image and return the most likely classes."""
    settings = request.app.state.settings
    started = time.monotonic()
    deadline = started + settings.request_timeout_seconds

    # Cheap checks first; nothing below the slot is touched for a bad request.
    require_multipart(request)
    if file is None:
        raise AppError(
            ErrorCode.MISSING_FILE, "The 'file' field is required.", {"parameter": "file"}
        )
    count = parse_top_k(top_k, settings)
    check_size(file, settings)
    if not service.is_ready:
        raise AppError(
            ErrorCode.MODEL_NOT_READY,
            "The model is not ready.",
            {"reason": not_ready_reason(service)},
        )

    # Waiting for a slot and the work itself share one deadline.
    queue_wait = min(settings.queue_wait_timeout_seconds, max(deadline - time.monotonic(), 0.0))
    await gate.acquire(queue_wait)
    acquired = time.monotonic()
    if acquired >= deadline:
        # Nothing was started yet. Starting now would make the work read an upload
        # that Starlette closes as soon as this request ends.
        gate.release()
        raise AppError(
            ErrorCode.TIMEOUT,
            "The request took too long to process.",
            {"timeout_seconds": settings.request_timeout_seconds},
        )
    task = gate.start(process_upload(file, count, service, settings))
    try:
        # shield: on timeout only the waiting stops, the task (and its slot) goes on.
        predictions = await asyncio.wait_for(
            asyncio.shield(task), max(deadline - time.monotonic(), 0.0)
        )
    except TimeoutError as exc:
        logger.warning(
            "Prediction passed the %s s deadline; its slot stays taken until it ends",
            settings.request_timeout_seconds,
        )
        raise AppError(
            ErrorCode.TIMEOUT,
            "The request took too long to process.",
            {"timeout_seconds": settings.request_timeout_seconds},
        ) from exc
    except OOM_ERRORS as exc:
        logger.exception("Out of memory while handling a prediction")
        raise AppError(
            ErrorCode.OUT_OF_MEMORY, "The server ran out of memory. Please retry later."
        ) from exc

    finished = time.monotonic()
    logger.info(
        "Prediction done: queue_wait_ms=%d processing_ms=%d top_k=%d",
        (acquired - started) * 1000,
        (finished - acquired) * 1000,
        count,
    )
    body = PredictResponse(
        predictions=[
            Prediction(
                rank=item["rank"],
                class_name=item["class_name"],
                confidence=round(item["confidence"], CONFIDENCE_DIGITS),
            )
            for item in predictions
        ],
        latency_ms=round((finished - started) * 1000),
        timestamp=utc_timestamp(),
    )
    return json_response(settings, body.model_dump(), headers={"Cache-Control": "no-cache"})
