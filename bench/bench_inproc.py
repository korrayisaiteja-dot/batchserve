"""Benchmark the serving layer without HTTP in the way.

Pushes N requests through DynamicBatcher + the real model at a fixed
concurrency and compares batch=1 with dynamic batching. This isolates what
batching buys you; HTTP parsing cost is the same either way.

    python bench/bench_inproc.py --requests 20000 --concurrency 64
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.batcher import DynamicBatcher  # noqa: E402
from app.model import ModelRegistry  # noqa: E402
from bench.bench import make_texts, pct  # noqa: E402


async def run(batch: int, wait_ms: float, texts: list[str], concurrency: int) -> dict:
    reg = ModelRegistry(ROOT / "models")
    model = reg.load()
    sizes: list[int] = []
    b = DynamicBatcher(
        lambda xs: model.predict_batch(xs, 0.45, "human_agent"),
        max_batch_size=batch, max_wait_ms=wait_ms, max_queue_size=100_000,
        on_batch=lambda n, _: sizes.append(n),
    )
    b.start()
    for t in texts[:100]:  # warm-up
        await b.submit(t)
    sizes.clear()
    lat: list[float] = []
    it = iter(texts)

    async def worker() -> None:
        for t in it:
            s = time.perf_counter()
            await b.submit(t)
            lat.append(time.perf_counter() - s)

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - start
    await b.stop()
    return {
        "rps": len(lat) / elapsed,
        "p50": pct(lat, 50) * 1000,
        "p95": pct(lat, 95) * 1000,
        "p99": pct(lat, 99) * 1000,
        "avg_batch": sum(sizes) / len(sizes),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=20000)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--wait-ms", type=float, default=2.0)
    args = ap.parse_args()
    texts = make_texts(args.requests)

    base = await run(1, 0.0, texts, args.concurrency)
    best = await run(args.batch, args.wait_ms, texts, args.concurrency)
    print(f"\n{args.requests} requests, concurrency {args.concurrency}\n")
    print("| setup | req/s | p50 ms | p95 ms | p99 ms | avg batch |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, r in (("batch=1", base),
                     (f"dynamic (<= {args.batch}, {args.wait_ms} ms)", best)):
        print(f"| {label} | {r['rps']:.0f} | {r['p50']:.1f} | {r['p95']:.1f} "
              f"| {r['p99']:.1f} | {r['avg_batch']:.1f} |")
    print(f"\nthroughput x{best['rps'] / base['rps']:.1f}, "
          f"p95 {base['p95'] / best['p95']:.1f}x lower")


if __name__ == "__main__":
    asyncio.run(main())
