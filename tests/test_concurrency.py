import asyncio

from src.concurrency import PredictionGate


def test_cancelled_work_still_releases_its_slot():
    async def scenario():
        gate = PredictionGate(1)
        await gate.acquire(0.1)
        task = gate.start(asyncio.sleep(10))
        assert gate.is_full

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)  # let the done callback run

        assert not gate.is_full

    asyncio.run(scenario())
