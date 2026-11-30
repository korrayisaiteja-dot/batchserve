"""FastAPI app: intent classification + query routing behind a dynamic batcher."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator

from . import metrics
from .batcher import DynamicBatcher, QueueFullError
from .cache import TTLCache
from .config import Settings
from .model import ModelRegistry, Prediction
from .ratelimit import TokenBucketLimiter

MAX_TEXT_LEN = 2_000
MAX_BULK = 64


# ---------------------------------------------------------------- schemas --
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LEN)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class BulkPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BULK)

    @field_validator("texts")
    @classmethod
    def each_valid(cls, v: list[str]) -> list[str]:
        for t in v:
            if not t.strip() or len(t) > MAX_TEXT_LEN:
                raise ValueError(f"each text must be 1-{MAX_TEXT_LEN} non-blank characters")
        return v


class IntentScore(BaseModel):
    intent: str
    score: float


class PredictResponse(BaseModel):
    intent: str
    confidence: float
    route: str
    model_version: str
    top_k: list[IntentScore]
    cached: bool = False

    @classmethod
    def from_prediction(cls, p: Prediction, cached: bool = False) -> PredictResponse:
        return cls(
            intent=p.intent,
            confidence=p.confidence,
            route=p.route,
            model_version=p.model_version,
            top_k=[IntentScore(intent=i, score=s) for i, s in p.top_k],
            cached=cached,
        )


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


# -------------------------------------------------------------------- app --
def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    registry = ModelRegistry(settings.model_dir)
    cache: TTLCache[tuple[str, str], Prediction] = TTLCache(
        settings.cache_size, settings.cache_ttl_s
    )
    limiter = TokenBucketLimiter(settings.rate_limit_per_s, settings.rate_limit_burst)

    def run_model(texts: Sequence[str]) -> list[Prediction]:
        return registry.active.predict_batch(
            texts, settings.min_confidence, ModelRegistry.FALLBACK_ROUTE
        )

    batcher: DynamicBatcher[str, Prediction] = DynamicBatcher(
        run_model,
        max_batch_size=settings.max_batch_size,
        max_wait_ms=settings.max_wait_ms,
        max_queue_size=settings.max_queue_size,
        on_batch=metrics.observe_batch,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        registry.load()
        batcher.start()
        yield
        await batcher.stop()

    app = FastAPI(title="batchserve", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.registry = registry
    app.state.cache = cache
    app.state.batcher = batcher

    # ------------------------------------------------------- dependencies --
    def client_key(request: Request, x_api_key: str | None = Header(default=None)) -> str:
        if settings.api_keys:
            if x_api_key not in settings.api_keys:
                raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")
            key = x_api_key
        else:
            key = request.client.host if request.client else "anonymous"
        ok, retry_after = limiter.allow(key)
        if not ok:
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": f"{max(1, round(min(retry_after, 3600)))}"},
            )
        return key

    async def predict_one(text: str) -> PredictResponse:
        version = registry.active.version
        ck = (version, _normalise(text))
        hit = cache.get(ck)
        if hit is not None:
            metrics.CACHE_HITS.inc()
            return PredictResponse.from_prediction(hit, cached=True)
        metrics.QUEUE_DEPTH.set(batcher.queue_depth)
        try:
            pred = await batcher.submit(text)
        except QueueFullError as exc:
            raise HTTPException(
                status_code=503, detail="server busy, retry shortly", headers={"Retry-After": "1"}
            ) from exc
        # Only cache if the model didn't change while we were waiting.
        if pred.model_version == version:
            cache.set(ck, pred)
        return PredictResponse.from_prediction(pred)

    # ------------------------------------------------------------ routes --
    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(body: PredictRequest, _: str = Depends(client_key)) -> PredictResponse:
        start = time.perf_counter()
        status = "ok"
        try:
            return await predict_one(body.text)
        except HTTPException as e:
            status = str(e.status_code)
            raise
        finally:
            metrics.REQUESTS.labels(status=status).inc()
            metrics.REQUEST_LATENCY.observe(time.perf_counter() - start)

    @app.post("/v1/predict/bulk", response_model=list[PredictResponse])
    async def predict_bulk(
        body: BulkPredictRequest, _: str = Depends(client_key)
    ) -> list[PredictResponse]:
        # Each text goes through the batcher, so a bulk call shares batches
        # with concurrent single requests instead of jumping the queue.
        return list(await asyncio.gather(*(predict_one(t) for t in body.texts)))

    @app.get("/v1/models")
    async def list_models() -> dict:
        active = registry.active
        return {
            "active": active.version,
            "available": registry.available(),
            "metrics": active.meta.get("metrics", {}),
        }

    @app.post("/v1/models/{version}/load")
    async def load_model(version: str, _: str = Depends(client_key)) -> dict:
        try:
            model = await asyncio.to_thread(registry.load, version)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e.args[0])) from e
        return {"active": model.version}

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict:
        try:
            version = registry.active.version
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail="model not loaded") from exc
        return {"status": "ready", "model_version": version, "queue_depth": batcher.queue_depth}

    @app.get("/metrics")
    async def prom() -> Response:
        return Response(generate_latest(metrics.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
