"""Shared pytest fixtures for image tests."""

from io import BytesIO

import pytest
from PIL import Image
from torchvision.models import MobileNet_V2_Weights

from src.config import Settings


@pytest.fixture
def make_image_bytes():
    """Return a factory that builds encoded image bytes in memory."""

    def _make(fmt="PNG", size=(64, 64), mode="RGB", color=None):
        img = Image.new(mode, size) if color is None else Image.new(mode, size, color)
        buf = BytesIO()
        img.save(buf, format=fmt)
        return buf.getvalue()

    return _make


@pytest.fixture
def settings():
    """Return default settings that ignore any local ``.env`` file."""
    return Settings(_env_file=None)


@pytest.fixture
def transform():
    """Return the torchvision preprocessing for MobileNetV2 (no download)."""
    return MobileNet_V2_Weights.DEFAULT.transforms()


@pytest.fixture(autouse=True)
def restore_upload_spooling():
    """Undo the process-wide spool threshold that ``create_app`` changes."""
    from starlette.formparsers import MultiPartParser

    original = MultiPartParser.spool_max_size
    yield
    MultiPartParser.spool_max_size = original
