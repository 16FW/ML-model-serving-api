"""Model loading, warm-up and inference."""

import logging
import time
from collections.abc import Callable
from typing import Literal

import torch
from torchvision import models

from src.config import Settings
from src.errors import AppError, ErrorCode

logger = logging.getLogger(__name__)

# model name -> (factory, pinned weights). IMAGENET1K_V2 is spelled out instead of
# DEFAULT because DEFAULT may point to different weights in a newer torchvision.
MODEL_REGISTRY = {
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V2),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
}

INPUT_SHAPE = [1, 3, 224, 224]
WARMUP_RUNS = 2
FAILURE_REASON = "Model failed to load"

Builder = Callable[[str], tuple[torch.nn.Module, Callable, list[str]]]
State = Literal["loading", "ready", "failed"]


def build_model(name: str) -> tuple[torch.nn.Module, Callable, list[str]]:
    """Create a pretrained model in evaluation mode.

    Args:
        name: Key of ``MODEL_REGISTRY``.

    Returns:
        A tuple of the model, the preprocessing transform that matches its
        weights, and the list of class names.
    """
    factory, weights = MODEL_REGISTRY[name]
    model = factory(weights=weights)
    model.eval()  # BatchNorm uses running statistics and Dropout is off
    return model, weights.transforms(), weights.meta["categories"]


def class_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Convert logits to probabilities with a softmax over all classes.

    Args:
        logits: Tensor of shape ``(batch, classes)``.

    Returns:
        Probabilities of the same shape; each row sums to 1.
    """
    return torch.softmax(logits, dim=-1)


def _weights_label(name: str) -> str:
    """Return a readable weights name such as ``MobileNet_V2_Weights.IMAGENET1K_V2``."""
    _, weights = MODEL_REGISTRY[name]
    return f"{type(weights).__name__}.{weights.name}"


class ModelService:
    """Holds the loaded model and serves predictions."""

    def __init__(self, settings: Settings, builder: Builder = build_model) -> None:
        """Create a service in the ``loading`` state.

        Args:
            settings: Application settings (model name, thread count, limits).
            builder: Function that creates the model; tests inject a fake one
                so no weights have to be downloaded.
        """
        self._settings = settings
        self._builder = builder
        self._state: State = "loading"
        self._failure_reason: str | None = None
        self._model: torch.nn.Module | None = None
        self._categories: list[str] = []
        self.transform: Callable | None = None

    @property
    def state(self) -> State:
        """Return the lifecycle state: ``loading``, ``ready`` or ``failed``."""
        return self._state

    @property
    def is_ready(self) -> bool:
        """Return whether the model is loaded, warmed up and serving."""
        return self._state == "ready"

    @property
    def failure_reason(self) -> str | None:
        """Return a client-safe reason when loading failed, otherwise ``None``."""
        return self._failure_reason

    def load(self) -> None:
        """Load the model and warm it up; never raises.

        On success the service becomes ready only after the warm-up passes.
        On any error it becomes ``failed``, the error and stack trace are
        logged, and the process keeps running so that ``/health`` can report
        the problem.
        """
        name = self._settings.model_name
        started = time.perf_counter()
        try:
            threads = self._settings.torch_num_threads
            if threads is not None:
                torch.set_num_threads(threads)
            logger.info("Loading model %s (%s)", name, _weights_label(name))
            model, transform, categories = self._builder(name)
            loaded = time.perf_counter()
            logger.info("Model %s loaded in %.2fs, warming up", name, loaded - started)
            with torch.inference_mode():
                for _ in range(WARMUP_RUNS):
                    model(torch.zeros(*INPUT_SHAPE))
            warmed = time.perf_counter()
        except Exception:
            self._state = "failed"
            self._failure_reason = FAILURE_REASON
            logger.exception("Model %s failed to load", name)
            return

        self._model = model
        self._categories = categories
        self.transform = transform
        self._state = "ready"  # set last: ready never comes before the model exists
        logger.info(
            "Model %s ready: load %.2fs, warm-up %.2fs, total %.2fs",
            name,
            loaded - started,
            warmed - loaded,
            warmed - started,
        )

    def predict(self, tensor: torch.Tensor, top_k: int) -> list[dict]:
        """Return the ``top_k`` most likely classes for one preprocessed image.

        Args:
            tensor: Input of shape ``(1, 3, 224, 224)``.
            top_k: Number of classes to return.

        Returns:
            A list of ``{"rank", "class_name", "confidence"}`` dicts, ordered by
            confidence from highest to lowest, with ranks starting at 1.

        Raises:
            AppError: ``MODEL_NOT_READY`` if the model is not serving, or
                ``INVALID_PARAMETER`` if ``top_k`` is out of range.
        """
        if not self.is_ready:
            raise AppError(ErrorCode.MODEL_NOT_READY, "Model is not ready.")

        max_k = min(self._settings.top_k_max, len(self._categories))
        if not 1 <= top_k <= max_k:
            raise AppError(
                ErrorCode.INVALID_PARAMETER,
                "top_k is out of range.",
                {"parameter": "top_k", "min": 1, "max": max_k, "actual": top_k},
            )

        with torch.inference_mode():
            probabilities = class_probabilities(self._model(tensor))
            values, indices = torch.topk(probabilities, top_k, dim=-1)

        return [
            {"rank": rank, "class_name": self._categories[index], "confidence": value}
            for rank, (value, index) in enumerate(
                zip(values[0].tolist(), indices[0].tolist()), start=1
            )
        ]

    def info(self) -> dict:
        """Return static information about the served model.

        Returns:
            A dict with the model name, framework, framework version, weights
            name, input shape and number of output classes (0 until loaded).
        """
        name = self._settings.model_name
        return {
            "name": name,
            "framework": "pytorch",
            "version": torch.__version__,
            "weights": _weights_label(name),
            "input_shape": list(INPUT_SHAPE),
            "output_classes": len(self._categories),
        }
