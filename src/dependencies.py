"""Dependencies and small helpers shared by the route modules."""

from fastapi import Request

from src.concurrency import PredictionGate
from src.model_loader import ModelService

LOADING_REASON = "Model is loading"


def get_service(request: Request) -> ModelService:
    """Return the model service stored on the application."""
    return request.app.state.service


def get_gate(request: Request) -> PredictionGate:
    """Return the gate that limits concurrent predictions."""
    return request.app.state.gate


def not_ready_reason(service: ModelService) -> str:
    """Explain why the model cannot serve requests right now."""
    return LOADING_REASON if service.state == "loading" else service.failure_reason
