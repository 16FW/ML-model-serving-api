import logging
import sys

import pytest
import torch

from src.errors import AppError, ErrorCode
from src.model_loader import (
    OOM_ERRORS,
    WARMUP_RUNS,
    ModelService,
    build_model,
    class_probabilities,
)

CATEGORIES = [f"class_{i}" for i in range(1000)]
INPUT = torch.zeros(1, 3, 224, 224)


class FixedLogits(torch.nn.Module):
    """Tiny model whose logits are 0..999, so class_999 always wins."""

    def forward(self, x):
        return torch.arange(1000, dtype=torch.float32).unsqueeze(0)


def fake_transform(img):
    return torch.zeros(3, 224, 224)


def fake_builder(name):
    return FixedLogits().eval(), fake_transform, CATEGORIES


@pytest.fixture
def ready_service(settings):
    service = ModelService(settings, builder=fake_builder)
    service.load()
    return service


def test_predict_before_load_raises_not_ready(settings):
    service = ModelService(settings, builder=fake_builder)
    assert service.state == "loading"
    with pytest.raises(AppError) as err:
        service.predict(INPUT, 5)
    assert err.value.code == ErrorCode.MODEL_NOT_READY


def test_load_success_makes_service_ready(ready_service):
    assert ready_service.is_ready
    assert ready_service.state == "ready"
    assert ready_service.failure_reason is None
    assert ready_service.transform is fake_transform


def test_load_failure_is_reported_not_raised(settings, caplog):
    def broken_builder(name):
        raise RuntimeError("weights missing")

    service = ModelService(settings, builder=broken_builder)
    with caplog.at_level(logging.ERROR):
        service.load()  # must not raise

    assert service.state == "failed"
    assert not service.is_ready
    assert service.failure_reason == "Model failed to load"
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)
    with pytest.raises(AppError) as err:
        service.predict(INPUT, 5)
    assert err.value.code == ErrorCode.MODEL_NOT_READY


def test_service_is_not_ready_during_warm_up(settings):
    seen = []

    class Spy(FixedLogits):
        def forward(self, x):
            seen.append(service.is_ready)
            return super().forward(x)

    service = ModelService(settings, builder=lambda name: (Spy(), fake_transform, CATEGORIES))
    service.load()

    assert seen == [False] * WARMUP_RUNS
    assert service.is_ready


@pytest.mark.parametrize("top_k", [1, 5, 10])
def test_predict_returns_ranked_top_k(ready_service, top_k):
    result = ready_service.predict(INPUT, top_k)

    assert len(result) == top_k
    assert [r["rank"] for r in result] == list(range(1, top_k + 1))
    confidences = [r["confidence"] for r in result]
    assert confidences == sorted(confidences, reverse=True)
    assert [r["class_name"] for r in result] == [f"class_{999 - i}" for i in range(top_k)]


def test_probabilities_over_all_classes_sum_to_one():
    probabilities = class_probabilities(FixedLogits()(INPUT))
    assert probabilities.sum().item() == pytest.approx(1.0, abs=0.01)


def test_top_k_confidences_sum_is_between_zero_and_one(ready_service):
    total = sum(r["confidence"] for r in ready_service.predict(INPUT, 5))
    assert 0 < total <= 1 + 1e-6


@pytest.mark.parametrize("top_k", [0, -1, 11])
def test_invalid_top_k_raises(ready_service, top_k):
    with pytest.raises(AppError) as err:
        ready_service.predict(INPUT, top_k)
    assert err.value.code == ErrorCode.INVALID_PARAMETER
    assert err.value.details["parameter"] == "top_k"
    assert err.value.details["max"] == 10


def test_info_has_required_fields(ready_service):
    info = ready_service.info()
    for key in ["name", "framework", "version", "weights", "input_shape", "output_classes"]:
        assert key in info
    assert info["input_shape"] == [1, 3, 224, 224]
    assert info["output_classes"] == 1000
    assert info["weights"] == "MobileNet_V2_Weights.IMAGENET1K_V2"


def test_torch_threads_are_set_only_when_configured(settings, monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)

    ModelService(settings, builder=fake_builder).load()
    assert calls == []

    configured = settings.model_copy(update={"torch_num_threads": 2})
    ModelService(configured, builder=fake_builder).load()
    assert calls == [2]


@pytest.mark.slow
def test_real_mobilenet_loads_and_predicts(settings):
    _, _, categories = build_model("mobilenet_v2")
    assert len(categories) == 1000
    assert all(isinstance(c, str) and c for c in categories)

    service = ModelService(settings)
    service.load()
    assert service.is_ready
    assert service.info()["output_classes"] == 1000
    assert len(service.predict(INPUT, 5)) == 5


class AllocatesTooMuchAfterWarmUp(FixedLogits):
    """Model whose real requests ask for more memory than any machine has."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        if self.calls > WARMUP_RUNS:
            return torch.empty(10**15)  # 4 PB, larger than the address space
        return super().forward(x)


@pytest.mark.skipif(sys.platform != "linux", reason="allocator message is Linux specific")
def test_real_cpu_allocation_failure_maps_to_out_of_memory(settings):
    service = ModelService(
        settings, builder=lambda name: (AllocatesTooMuchAfterWarmUp(), fake_transform, CATEGORIES)
    )
    service.load()

    with pytest.raises(AppError) as err:
        service.predict(INPUT, 5)

    assert err.value.code == ErrorCode.OUT_OF_MEMORY
    assert err.value.status_code == 503


class FailsAfterWarmUp(FixedLogits):
    """Model that passes the warm-up and then raises on every real request."""

    def __init__(self, error):
        super().__init__()
        self.error = error
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        if self.calls > WARMUP_RUNS:
            raise self.error
        return super().forward(x)


def make_failing_service(settings, error):
    service = ModelService(
        settings, builder=lambda name: (FailsAfterWarmUp(error), fake_transform, CATEGORIES)
    )
    service.load()
    assert service.is_ready
    return service


def test_info_is_static_before_load(settings):
    info = ModelService(settings, builder=fake_builder).info()
    assert info["output_classes"] == 1000
    assert info["input_shape"] == [1, 3, 224, 224]
    assert info["version"] == torch.__version__


def test_wrong_input_shape_is_a_server_error(ready_service, caplog):
    with caplog.at_level(logging.ERROR):
        with pytest.raises(AppError) as err:
            ready_service.predict(torch.zeros(1, 3, 100, 100), 5)
    assert err.value.code == ErrorCode.MODEL_ERROR
    assert any(r.levelno == logging.ERROR for r in caplog.records)


def test_inference_error_becomes_model_error(settings, caplog):
    service = make_failing_service(settings, RuntimeError("secret internal detail"))
    with caplog.at_level(logging.ERROR), pytest.raises(AppError) as err:
        service.predict(INPUT, 5)

    assert err.value.code == ErrorCode.MODEL_ERROR
    assert "secret internal detail" not in str(err.value)
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)


@pytest.mark.parametrize("error_type", OOM_ERRORS)
def test_out_of_memory_becomes_503_error(settings, caplog, error_type):
    service = make_failing_service(settings, error_type("out of memory"))
    with caplog.at_level(logging.ERROR), pytest.raises(AppError) as err:
        service.predict(INPUT, 5)

    assert err.value.code == ErrorCode.OUT_OF_MEMORY
    assert err.value.status_code == 503
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)
