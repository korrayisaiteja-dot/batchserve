"""Load test: batching on vs off.

Starts the server twice (MAX_BATCH_SIZE=1, then the batched setting), fires
N unique requests at a fixed concurrency, and prints throughput and latency
percentiles. The cache is disabled so every request reaches the model.

    python bench/bench.py --requests 4000 --concurrency 64
"""
from __future__ import annotations

import argparse
import asyncio
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
WORDS = ("order refund cancel password payment address track parcel charged login "
         "warranty agent delivery account card upi blue size human status").split()


def make_texts(n: int, seed: int = 0) -> list[str]:
    rnd = random.Random(seed)
    return [" ".join(rnd.choices(WORDS, k=rnd.randint(4, 12))) + f" #{i}" for i in range(n)]


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


async def wait_ready(url: str, timeout: float = 30) -> None:
    deadline = time.time() + timeout
    async with httpx.AsyncClient() as c:
        while time.time() < deadline:
            try:
                if (await c.get(f"{url}/readyz")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.2)
    raise RuntimeError("server did not become ready")


async def load(url: str, texts: list[str], concurrency: int) -> dict:
    lat: list[float] = []
    errors = 0
    it = iter(texts)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)

    async with httpx.AsyncClient(base_url=url, limits=limits, timeout=30) as c:
        # warm-up
        warm = (c.post("/v1/predict", json={"text": f"warm {i}"}) for i in range(50))
        await asyncio.gather(*warm)

        async def worker() -> None:
            nonlocal errors
            for t in it:
                s = time.perf_counter()
                r = await c.post("/v1/predict", json={"text": t})
                lat.append(time.perf_counter() - s)
                if r.status_code != 200:
                    errors += 1

        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        elapsed = time.perf_counter() - start

    return {
        "rps": len(lat) / elapsed,
        "p50_ms": pct(lat, 50) * 1000,
        "p95_ms": pct(lat, 95) * 1000,
        "p99_ms": pct(lat, 99) * 1000,
        "mean_ms": statistics.mean(lat) * 1000,
        "errors": errors,
    }


def run_server(port: int, batch: int, wait_ms: float) -> subprocess.Popen:
    env = {
        **os.environ,
        "MAX_BATCH_SIZE": str(batch),
        "MAX_WAIT_MS": str(wait_ms),
        "CACHE_SIZE": "0",
        "RATE_LIMIT_PER_S": "1000000",
        "RATE_LIMIT_BURST": "1000000",
    }
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port),
         "--log-level", "warning", "--no-access-log"],
        cwd=ROOT, env=env,
    )


async def bench_one(label: str, batch: int, wait_ms: float, args) -> dict:
    proc = run_server(args.port, batch, wait_ms)
    try:
        url = f"http://127.0.0.1:{args.port}"
        await wait_ready(url)
        res = await load(url, make_texts(args.requests), args.concurrency)
    finally:
        proc.terminate()
        proc.wait()
    res["label"] = label
    return res


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=4000)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--wait-ms", type=float, default=5.0)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    rows = [
        await bench_one("no batching (batch=1)", 1, 0.0, args),
        await bench_one(f"dynamic batching (batch<={args.batch}, wait={args.wait_ms}ms)",
                        args.batch, args.wait_ms, args),
    ]
    print(f"\n{args.requests} requests, concurrency {args.concurrency}, cache off\n")
    print("| setup | req/s | p50 ms | p95 ms | p99 ms | errors |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['label']} | {r['rps']:.0f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} "
              f"| {r['p99_ms']:.1f} | {r['errors']} |")
    base, best = rows[0], rows[1]
    print(f"\nthroughput x{best['rps'] / base['rps']:.1f}, "
          f"p95 {base['p95_ms']:.0f} ms -> {best['p95_ms']:.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
