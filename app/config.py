"""Runtime settings, read from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    model_dir: str = field(default_factory=lambda: os.getenv("MODEL_DIR", "models"))
    # Dynamic batching
    max_batch_size: int = field(default_factory=lambda: _env_int("MAX_BATCH_SIZE", 32))
    max_wait_ms: float = field(default_factory=lambda: _env_float("MAX_WAIT_MS", 5.0))
    max_queue_size: int = field(default_factory=lambda: _env_int("MAX_QUEUE_SIZE", 2048))
    # Response cache
    cache_size: int = field(default_factory=lambda: _env_int("CACHE_SIZE", 10_000))
    cache_ttl_s: float = field(default_factory=lambda: _env_float("CACHE_TTL_S", 300.0))
    # Rate limiting (per API key, token bucket)
    rate_limit_per_s: float = field(default_factory=lambda: _env_float("RATE_LIMIT_PER_S", 200.0))
    rate_limit_burst: int = field(default_factory=lambda: _env_int("RATE_LIMIT_BURST", 400))
    # Comma separated list. Empty means auth is disabled (local dev).
    api_keys: frozenset[str] = field(
        default_factory=lambda: frozenset(
            k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()
        )
    )
    # Below this confidence the router sends the query to the fallback route.
    min_confidence: float = field(default_factory=lambda: _env_float("MIN_CONFIDENCE", 0.45))
