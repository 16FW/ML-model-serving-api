"""Bound the number of predictions that run at the same time."""

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any, TypeVar

from src.errors import AppError, ErrorCode

logger = logging.getLogger(__name__)

T = TypeVar("T")


class PredictionGate:
    """Allow only a fixed number of predictions to run at once.

    A slot is handed back when the work really ends, not when the request does.
    A thread cannot be stopped, so after a timeout the prediction keeps running;
    returning its slot earlier would let new work start on top of it and exceed
    the limit.
    """

    def __init__(self, max_concurrent: int) -> None:
        """Create the gate.

        Args:
            max_concurrent: Largest number of predictions that may run together.
        """
        self._semaphore = asyncio.Semaphore(max_concurrent)

    @property
    def is_full(self) -> bool:
        """Return whether every slot is taken."""
        return self._semaphore.locked()

    async def acquire(self, timeout: float) -> None:
        """Wait up to ``timeout`` seconds for a free slot.

        Waiting is asynchronous, so a queued request does not occupy a thread.

        Args:
            timeout: Longest time to wait, in seconds.

        Raises:
            AppError: ``SERVER_BUSY`` if no slot became free in time.
        """
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout)
        except TimeoutError as exc:
            raise AppError(
                ErrorCode.SERVER_BUSY,
                "The server is busy. Please retry later.",
                {"queue_wait_seconds": round(timeout, 2)},
            ) from exc

    def release(self) -> None:
        """Hand back a slot that was acquired but never used for work."""
        self._semaphore.release()

    def start(self, work: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        """Run ``work`` in the slot that was just acquired.

        Call this right after ``acquire`` with no ``await`` in between, so that
        a cancellation cannot lose the slot. The slot is released when the task
        finishes, whatever the reason, and never earlier. Never cancel the task:
        a cancelled task would release the slot while its thread keeps running.

        Args:
            work: Coroutine that does the protected work.

        Returns:
            The task running ``work``.
        """
        task = asyncio.create_task(work)
        task.add_done_callback(self._release)
        return task

    def _release(self, task: asyncio.Task[Any]) -> None:
        self._semaphore.release()
        if task.cancelled():
            outcome = "cancelled"
        elif task.exception() is not None:
            outcome = "failed"
        else:
            outcome = "completed"
        logger.debug("Prediction slot released (%s)", outcome)
