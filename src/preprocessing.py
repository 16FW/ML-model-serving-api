"""Image validation, decoding and conversion into model input tensors."""

from collections.abc import Callable
from io import BytesIO

import torch
from PIL import Image, ImageOps

from src.config import Settings
from src.errors import AppError, ErrorCode

ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "GIF"}


def decode_image(data: bytes, settings: Settings) -> Image.Image:
    """Validate uploaded bytes and decode them into an RGB image.

    The order matters: the format and the size are checked from the header
    before any pixel data is decoded, so oversized images never reach memory.
    After decoding, the EXIF orientation is applied so that photos taken in
    portrait mode are upright, as the model expects.

    Args:
        data: Raw bytes of the uploaded file.
        settings: Application settings that provide the dimension limit.

    Returns:
        The decoded image in RGB mode.

    Raises:
        AppError: ``EMPTY_FILE`` for empty input, ``INVALID_IMAGE_FORMAT`` for
            files that are not a supported or intact image, and
            ``IMAGE_DIMENSIONS_TOO_LARGE`` when a side exceeds the limit.
    """
    if not data:
        raise AppError(ErrorCode.EMPTY_FILE, "Uploaded file is empty.")

    limit = settings.max_image_dimension
    try:
        img = Image.open(BytesIO(data))
    except Image.DecompressionBombError as exc:
        raise AppError(
            ErrorCode.IMAGE_DIMENSIONS_TOO_LARGE,
            "Image has too many pixels.",
            {"max_dimension": limit},
        ) from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise AppError(ErrorCode.INVALID_IMAGE_FORMAT, "File is not a valid image.") from exc

    if img.format not in ALLOWED_FORMATS:
        raise AppError(
            ErrorCode.INVALID_IMAGE_FORMAT,
            "Unsupported image format.",
            {"format": img.format, "allowed": sorted(ALLOWED_FORMATS)},
        )

    width, height = img.size
    if width > limit or height > limit:
        raise AppError(
            ErrorCode.IMAGE_DIMENSIONS_TOO_LARGE,
            "Image dimensions exceed the limit.",
            {"max_dimension": limit, "actual": [width, height]},
        )

    try:
        img.load()
        # in_place=True: no copy when no rotation is needed (a copy costs
        # width * height * 3 bytes, 48 MiB at 4096 x 4096).
        ImageOps.exif_transpose(img, in_place=True)
    except (OSError, ValueError, SyntaxError) as exc:
        raise AppError(
            ErrorCode.INVALID_IMAGE_FORMAT, "Image data is corrupted or truncated."
        ) from exc

    return _to_rgb(img)


def _to_rgb(img: Image.Image) -> Image.Image:
    """Return an RGB image, avoiding a copy when the input is already RGB.

    Any kind of transparency (alpha channel, palette or color-key
    transparency, premultiplied modes) is composited onto white.
    """
    if img.has_transparency_data:
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if img.mode == "RGB":
        return img
    return img.convert("RGB")


def image_to_tensor(
    img: Image.Image, transform: Callable[[Image.Image], torch.Tensor]
) -> torch.Tensor:
    """Convert an RGB image into a model input tensor.

    Args:
        img: RGB image returned by ``decode_image``.
        transform: Preprocessing pipeline that matches the model weights.

    Returns:
        A float32 tensor of shape ``(1, 3, 224, 224)``.
    """
    return transform(img).unsqueeze(0)
