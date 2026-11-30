"""Prometheus metrics. Scraped from GET /metrics."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()

REQUESTS = Counter(
    "batchserve_requests_total", "Prediction requests", ["status"], registry=REGISTRY
)
REQUEST_LATENCY = Histogram(
    "batchserve_request_latency_seconds",
    "End-to-end latency of /v1/predict",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
    registry=REGISTRY,
)
BATCH_SIZE = Histogram(
    "batchserve_batch_size",
    "Number of requests per model call",
    buckets=(1, 2, 4, 8, 16, 32, 64, 128),
    registry=REGISTRY,
)
BATCH_LATENCY = Histogram(
    "batchserve_batch_latency_seconds",
    "Time spent inside the model per batch",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1),
    registry=REGISTRY,
)
CACHE_HITS = Counter("batchserve_cache_hits_total", "Cache hits", registry=REGISTRY)
QUEUE_DEPTH = Gauge("batchserve_queue_depth", "Requests waiting for a batch", registry=REGISTRY)


def observe_batch(size: int, seconds: float) -> None:
    BATCH_SIZE.observe(size)
    BATCH_LATENCY.observe(seconds)
