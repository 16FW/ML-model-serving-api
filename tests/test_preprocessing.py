import os
import random
from io import BytesIO

import pytest
import torch
from PIL import Image

from src.errors import AppError, ErrorCode
from src.preprocessing import decode_image, image_to_tensor

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "BMP", "GIF"])
def test_supported_formats_produce_model_input(make_image_bytes, settings, transform, fmt):
    img = decode_image(make_image_bytes(fmt=fmt), settings)
    tensor = image_to_tensor(img, transform)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32


@pytest.mark.parametrize(
    "fmt,mode",
    [("PNG", "L"), ("PNG", "P"), ("PNG", "RGBA"), ("JPEG", "L"), ("JPEG", "CMYK")],
)
def test_all_modes_are_converted_to_rgb(make_image_bytes, settings, fmt, mode):
    img = decode_image(make_image_bytes(fmt=fmt, mode=mode), settings)
    assert img.mode == "RGB"


def test_transparent_pixels_become_white(make_image_bytes, settings):
    data = make_image_bytes(fmt="PNG", mode="RGBA", color=(0, 0, 0, 0))
    img = decode_image(data, settings)
    assert img.getpixel((0, 0)) == (255, 255, 255)


def test_text_disguised_as_image_is_rejected(settings):
    with pytest.raises(AppError) as err:
        decode_image(b"this is not an image, just text", settings)
    assert err.value.code == ErrorCode.INVALID_IMAGE_FORMAT


def test_empty_bytes_are_rejected(settings):
    with pytest.raises(AppError) as err:
        decode_image(b"", settings)
    assert err.value.code == ErrorCode.EMPTY_FILE


def test_truncated_jpeg_fails_at_decode_time(settings):
    noise = Image.frombytes("RGB", (128, 128), os.urandom(128 * 128 * 3))
    buf = BytesIO()
    noise.save(buf, format="JPEG")
    truncated = buf.getvalue()[: len(buf.getvalue()) // 2]

    Image.open(BytesIO(truncated))  # header is intact, so open() succeeds

    with pytest.raises(AppError) as err:
        decode_image(truncated, settings)
    assert err.value.code == ErrorCode.INVALID_IMAGE_FORMAT


def test_unsupported_format_is_rejected(make_image_bytes, settings):
    with pytest.raises(AppError) as err:
        decode_image(make_image_bytes(fmt="WEBP"), settings)
    assert err.value.code == ErrorCode.INVALID_IMAGE_FORMAT
    assert err.value.details["format"] == "WEBP"


def test_dimension_limit_boundary(make_image_bytes, settings):
    decode_image(make_image_bytes(size=(4096, 1)), settings)

    with pytest.raises(AppError) as err:
        decode_image(make_image_bytes(size=(4097, 1)), settings)
    assert err.value.code == ErrorCode.IMAGE_DIMENSIONS_TOO_LARGE
    assert err.value.details == {"max_dimension": 4096, "actual": [4097, 1]}


def test_pillow_decompression_bomb_is_mapped(make_image_bytes, settings, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(AppError) as err:
        decode_image(make_image_bytes(size=(64, 64)), settings)
    assert err.value.code == ErrorCode.IMAGE_DIMENSIONS_TOO_LARGE


def test_white_image_is_normalized_per_channel(make_image_bytes, settings, transform):
    img = decode_image(make_image_bytes(color=(255, 255, 255)), settings)
    tensor = image_to_tensor(img, transform)
    for channel in range(3):
        expected = torch.full((224, 224), (1 - MEAN[channel]) / STD[channel])
        assert torch.allclose(tensor[0, channel], expected, atol=1e-4)


def test_same_input_gives_same_tensor(make_image_bytes, settings, transform):
    data = make_image_bytes(fmt="JPEG")
    first = image_to_tensor(decode_image(data, settings), transform)
    second = image_to_tensor(decode_image(data, settings), transform)
    assert torch.equal(first, second)


def test_rgb_image_is_not_copied(make_image_bytes, settings, monkeypatch):
    data = make_image_bytes(fmt="PNG", mode="RGB")

    def fail(*args, **kwargs):
        raise AssertionError("convert() must not be called for a plain RGB image")

    monkeypatch.setattr(Image.Image, "convert", fail)
    assert decode_image(data, settings).mode == "RGB"


def test_la_image_composites_on_white(make_image_bytes, settings):
    img = decode_image(make_image_bytes(fmt="PNG", mode="LA", color=(0, 0)), settings)
    assert img.getpixel((0, 0)) == (255, 255, 255)


def test_palette_transparency_composites_on_white(settings):
    buf = BytesIO()
    Image.new("P", (8, 8), 0).save(buf, format="PNG", transparency=0)
    img = decode_image(buf.getvalue(), settings)
    assert img.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize(
    "orientation,expected_size,red_pixel",
    [
        (1, (40, 20), (0, 0)),
        (3, (40, 20), (39, 19)),
        (6, (20, 40), (19, 0)),
        (8, (20, 40), (0, 39)),
    ],
)
def test_exif_orientation_is_applied(settings, orientation, expected_size, red_pixel):
    img = Image.new("RGB", (40, 20))
    img.putpixel((0, 0), (255, 0, 0))
    exif = img.getexif()
    exif[0x0112] = orientation  # EXIF Orientation tag
    buf = BytesIO()
    img.save(buf, format="PNG", exif=exif)

    result = decode_image(buf.getvalue(), settings)

    assert result.size == expected_size
    assert result.getpixel(red_pixel) == (255, 0, 0)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "BMP", "GIF"])
def test_corrupted_bytes_never_leak_unexpected_exceptions(settings, fmt):
    rng = random.Random(0)
    noise = Image.frombytes("RGB", (96, 96), rng.randbytes(96 * 96 * 3))
    buf = BytesIO()
    noise.save(buf, format=fmt)
    data = buf.getvalue()

    cases = [data[: len(data) * i // 20] for i in range(1, 20)]
    for _ in range(300):
        corrupted = bytearray(data)
        for _ in range(rng.randint(1, 5)):
            corrupted[rng.randrange(len(corrupted))] = rng.getrandbits(8)
        cases.append(bytes(corrupted))

    for case in cases:
        try:
            decode_image(case, settings)
        except AppError:
            pass  # any other exception type fails this test
