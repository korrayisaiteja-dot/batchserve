"""Dynamic micro-batching.

Requests are put on a queue. A single worker pulls up to ``max_batch_size``
items, waiting at most ``max_wait_ms`` after the first item arrives, and runs
the model once for the whole batch. Each caller gets its own result back
through a future.

This is the same idea model servers like Triton and TorchServe use: one
vectorised call is much cheaper than N small ones, at the cost of a few
milliseconds of extra latency for the first request in a batch.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

In = TypeVar("In")
Out = TypeVar("Out")


class QueueFullError(RuntimeError):
    """Raised when the server is overloaded and should shed load (HTTP 503)."""


@dataclass
class _Item(Generic[In, Out]):
    payload: In
    future: asyncio.Future[Out]
    enqueued_at: float


class DynamicBatcher(Generic[In, Out]):
    def __init__(
        self,
        fn: Callable[[Sequence[In]], Sequence[Out]],
        max_batch_size: int = 32,
        max_wait_ms: float = 5.0,
        max_queue_size: int = 2048,
        on_batch: Callable[[int, float], None] | None = None,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self._fn = fn
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000.0
        self._queue: asyncio.Queue[_Item[In, Out]] = asyncio.Queue(maxsize=max_queue_size)
        self._worker: asyncio.Task[None] | None = None
        self._on_batch = on_batch

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="dynamic-batcher")

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None
        # Fail anything still waiting so callers don't hang forever.
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if not item.future.done():
                item.future.set_exception(RuntimeError("batcher stopped"))

    def swap_fn(self, fn: Callable[[Sequence[In]], Sequence[Out]]) -> None:
        """Point the batcher at a new model. Takes effect from the next batch."""
        self._fn = fn

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    # -- public API ----------------------------------------------------------
    async def submit(self, payload: In) -> Out:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Out] = loop.create_future()
        try:
            self._queue.put_nowait(_Item(payload, fut, time.perf_counter()))
        except asyncio.QueueFull as exc:
            raise QueueFullError("inference queue is full") from exc
        return await fut

    # -- worker --------------------------------------------------------------
    async def _collect(self) -> list[_Item[In, Out]]:
        first = await self._queue.get()
        batch = [first]
        deadline = time.perf_counter() + self.max_wait_s
        while len(batch) < self.max_batch_size:
            # Grab whatever is already queued without waiting.
            while len(batch) < self.max_batch_size and not self._queue.empty():
                batch.append(self._queue.get_nowait())
            if len(batch) >= self.max_batch_size:
                break
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            # Short sleeps are much cheaper than asyncio.wait_for(queue.get()),
            # which creates a task and a timer for every single item.
            await asyncio.sleep(min(remaining, 0.0005))
        return batch

    async def _run(self) -> None:
        while True:
            batch = await self._collect()
            # Skip callers that already gave up (client disconnected).
            live = [it for it in batch if not it.future.cancelled()]
            if not live:
                continue
            started = time.perf_counter()
            try:
                # Model code is CPU-bound and synchronous; run it off the event loop.
                results = await asyncio.to_thread(self._fn, [it.payload for it in live])
                if len(results) != len(live):
                    raise RuntimeError(
                        f"model returned {len(results)} results for {len(live)} inputs"
                    )
            except Exception as exc:  # noqa: BLE001 - forwarded to every caller
                for it in live:
                    if not it.future.done():
                        it.future.set_exception(exc)
                continue
            for it, res in zip(live, results, strict=True):
                if not it.future.done():
                    it.future.set_result(res)
            if self._on_batch:
                self._on_batch(len(live), time.perf_counter() - started)
