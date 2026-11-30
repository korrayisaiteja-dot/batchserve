import asyncio

import pytest

from app.batcher import DynamicBatcher, QueueFullError


def run(coro):
    return asyncio.run(coro)


def test_concurrent_requests_share_one_batch():
    calls: list[int] = []

    def fn(xs):
        calls.append(len(xs))
        return [x * 2 for x in xs]

    async def main():
        b = DynamicBatcher(fn, max_batch_size=16, max_wait_ms=20)
        b.start()
        out = await asyncio.gather(*(b.submit(i) for i in range(10)))
        await b.stop()
        return out

    assert run(main()) == [i * 2 for i in range(10)]
    assert calls == [10]  # all ten served by a single model call


def test_batch_size_is_capped():
    calls: list[int] = []

    def fn(xs):
        calls.append(len(xs))
        return xs

    async def main():
        b = DynamicBatcher(fn, max_batch_size=4, max_wait_ms=20)
        b.start()
        await asyncio.gather(*(b.submit(i) for i in range(10)))
        await b.stop()

    run(main())
    assert max(calls) <= 4
    assert sum(calls) == 10


def test_results_go_back_to_the_right_caller():
    async def main():
        b = DynamicBatcher(lambda xs: [f"r{x}" for x in xs], max_batch_size=8, max_wait_ms=5)
        b.start()
        out = await asyncio.gather(*(b.submit(i) for i in [5, 1, 9, 3]))
        await b.stop()
        return out

    assert run(main()) == ["r5", "r1", "r9", "r3"]


def test_model_error_reaches_every_caller_and_worker_survives():
    state = {"fail": True}

    def fn(xs):
        if state["fail"]:
            raise ValueError("boom")
        return xs

    async def main():
        b = DynamicBatcher(fn, max_batch_size=8, max_wait_ms=5)
        b.start()
        res = await asyncio.gather(*(b.submit(i) for i in range(3)), return_exceptions=True)
        state["fail"] = False
        after = await b.submit(42)
        await b.stop()
        return res, after

    res, after = run(main())
    assert all(isinstance(r, ValueError) for r in res)
    assert after == 42


def test_queue_full_sheds_load():
    async def main():
        b = DynamicBatcher(lambda xs: xs, max_batch_size=1, max_wait_ms=1, max_queue_size=2)
        # Worker not started, so the queue fills up.
        t1 = asyncio.ensure_future(b.submit(1))
        t2 = asyncio.ensure_future(b.submit(2))
        await asyncio.sleep(0)
        with pytest.raises(QueueFullError):
            await b.submit(3)
        b.start()
        assert await asyncio.gather(t1, t2) == [1, 2]
        await b.stop()

    run(main())


def test_swap_fn_applies_to_next_batch():
    async def main():
        b = DynamicBatcher(lambda xs: ["old"] * len(xs), max_batch_size=4, max_wait_ms=1)
        b.start()
        first = await b.submit(0)
        b.swap_fn(lambda xs: ["new"] * len(xs))
        second = await b.submit(0)
        await b.stop()
        return first, second

    assert run(main()) == ("old", "new")
