# batchserve

[![CI](https://github.com/korrayisaiteja-dot/batchserve/actions/workflows/ci.yml/badge.svg)](https://github.com/korrayisaiteja-dot/batchserve/actions/workflows/ci.yml)

A small, production-style **ML inference service**. It classifies customer-support messages into intents and routes each one to the service that should handle it. Most of the work is in the serving layer: dynamic batching, caching, rate limiting, hot model swaps and metrics.

```
POST /v1/predict  {"text": "my card got charged twice"}
→ {"intent": "payment_issue", "confidence": 0.86, "route": "payments_service",
   "model_version": "v1", "top_k": [...], "cached": false}
```

## Why I built it

At work I build REST APIs for a conversational AI platform, so intent classification and query routing are familiar. This project covers the part I wanted to understand better: what happens between "the model works in a notebook" and "the model serves thousands of requests a second without falling over".

## What's inside

| Piece | What it does | File |
|---|---|---|
| **Dynamic batcher** | Queues concurrent requests and runs the model once per batch. The batch closes at `MAX_BATCH_SIZE` requests or `MAX_WAIT_MS` after the first one arrives. Each caller gets its own result through an `asyncio.Future`. | `app/batcher.py` |
| **Back-pressure** | The queue has a fixed size. Once it's full, the API returns `503` with `Retry-After` instead of letting latency grow without limit. | `app/batcher.py` |
| **Model registry** | Versioned models on disk (`models/v1`, `models/v2`, …). `POST /v1/models/{v}/load` swaps the live model with no downtime: in-flight batches finish on the old model. | `app/model.py` |
| **Confidence fallback** | When the model isn't confident enough, the query goes to `human_agent` rather than to the wrong service. | `app/model.py` |
| **LRU + TTL cache** | Repeated queries skip the model. The cache key includes the model version, so a model swap never serves stale answers. | `app/cache.py` |
| **Rate limiting** | A token bucket per API key (or per client IP when auth is off). Returns `429` with `Retry-After`. | `app/ratelimit.py` |
| **Auth** | Optional `X-API-Key` header check. | `app/main.py` |
| **Observability** | Prometheus metrics for request latency, batch size, model time per batch, cache hits and queue depth. | `app/metrics.py` |
| **Training** | TF-IDF (word plus character n-grams, which handles typos) and logistic regression, with stratified 5-fold cross-validation. | `training/train.py` |
| **Tests + CI** | 22 pytest tests. GitHub Actions runs lint and tests on Python 3.11 and 3.12, then builds the Docker image and smoke-tests it. | `tests/`, `.github/` |

## Benchmark: what batching buys

The serving layer alone (batcher plus the real model, no HTTP), 20,000 requests at 64 concurrent callers on a 2-vCPU machine:

| setup | req/s | p50 ms | p95 ms | p99 ms | avg batch |
|---|---:|---:|---:|---:|---:|
| batch = 1 | 486 | 128.9 | 168.0 | 175.6 | 1.0 |
| dynamic (≤ 32, 2 ms wait) | **6,630** | **9.2** | **12.8** | **16.8** | 32.0 |

That's **13.7× more throughput and about 13× lower p95 latency**. The reason is that one vectorised `predict_proba` over 32 texts costs about 2.6 ms, while 32 separate calls cost about 38 ms.

Reproduce it with `python bench/bench_inproc.py`. `bench/bench.py` runs the same comparison end to end over HTTP. On a small machine the HTTP stack becomes the bottleneck before the model does, so run that one on a machine with several cores.

## A note on the model

The dataset (`training/data/intents.csv`) is small: 92 hand-written examples across 8 intents. Cross-validated accuracy is about 74%. That's fine here, because the project is about serving rather than squeezing accuracy out of a toy dataset. The model sits behind a single `predict_batch` call, so it can be replaced with a fine-tuned transformer or an embedding model without touching the API, batcher or cache.

## Run it

```bash
pip install -r requirements-dev.txt
python -m training.train          # writes models/v1
uvicorn app.main:app --reload     # http://localhost:8000/docs
pytest -q
```

With Docker and Prometheus:

```bash
docker compose up --build         # API on :8000, Prometheus on :9090
```

## Configuration

| env var | default | meaning |
|---|---|---|
| `MAX_BATCH_SIZE` | 32 | max requests per model call (1 = batching off) |
| `MAX_WAIT_MS` | 5 | how long the first request in a batch waits for others |
| `MAX_QUEUE_SIZE` | 2048 | queue length before returning 503 |
| `CACHE_SIZE` / `CACHE_TTL_S` | 10000 / 300 | response cache |
| `RATE_LIMIT_PER_S` / `RATE_LIMIT_BURST` | 200 / 400 | token bucket per client |
| `API_KEYS` | *(empty)* | comma-separated keys; empty disables auth |
| `MIN_CONFIDENCE` | 0.45 | below this, the query routes to `human_agent` |

## API

| method | path | |
|---|---|---|
| POST | `/v1/predict` | classify one message |
| POST | `/v1/predict/bulk` | up to 64 messages; they share batches with live traffic |
| GET | `/v1/models` | active version, available versions, CV metrics |
| POST | `/v1/models/{version}/load` | hot-swap the model |
| GET | `/healthz`, `/readyz` | liveness / readiness |
| GET | `/metrics` | Prometheus |

## What I'd add next

- Swap in a sentence-transformer encoder, exported to ONNX with INT8 quantisation, and compare latency against accuracy.
- Redis for the cache and rate limiter, so several replicas share state.
- Shadow deployments: send traffic to v1 and v2 at once and compare their predictions before switching.

## License

MIT
