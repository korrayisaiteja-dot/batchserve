from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from training import train


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("models")
    texts, labels = train.load_data()
    import json

    import joblib

    for v in ("v1", "v2"):
        (d / v).mkdir()
        joblib.dump(train.build_pipeline().fit(texts, labels), d / v / "model.joblib")
        (d / v / "meta.json").write_text(json.dumps({"version": v, "routes": train.ROUTES}))
    return d


def make_client(model_dir: Path, **overrides) -> TestClient:
    s = Settings(model_dir=str(model_dir), max_wait_ms=2, **overrides)
    return TestClient(create_app(s))


def test_predict_routes_query(model_dir):
    with make_client(model_dir) as c:
        r = c.post("/v1/predict", json={"text": "please cancel my order"})
        assert r.status_code == 200
        body = r.json()
        assert body["intent"] == "cancel_order"
        assert body["route"] == "orders_service"
        assert body["model_version"] == "v2"  # newest version loads by default
        assert len(body["top_k"]) == 3


def test_second_identical_request_is_cached(model_dir):
    with make_client(model_dir) as c:
        a = c.post("/v1/predict", json={"text": "Where is my ORDER"}).json()
        b = c.post("/v1/predict", json={"text": "where is   my order"}).json()
        assert a["cached"] is False and b["cached"] is True
        assert a["intent"] == b["intent"]


def test_low_confidence_falls_back_to_human(model_dir):
    with make_client(model_dir, min_confidence=0.99) as c:
        r = c.post("/v1/predict", json={"text": "hmm"}).json()
        assert r["route"] == "human_agent"


def test_bulk_predict(model_dir):
    with make_client(model_dir) as c:
        r = c.post("/v1/predict/bulk", json={"texts": ["forgot my password", "refund please"]})
        assert r.status_code == 200
        assert [x["intent"] for x in r.json()] == ["account_login", "refund_request"]


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {"text": "x" * 2001}, {}])
def test_rejects_bad_input(model_dir, payload):
    with make_client(model_dir) as c:
        assert c.post("/v1/predict", json=payload).status_code == 422


def test_api_key_required_when_configured(model_dir):
    with make_client(model_dir, api_keys=frozenset({"secret"})) as c:
        assert c.post("/v1/predict", json={"text": "hi"}).status_code == 401
        ok = c.post("/v1/predict", json={"text": "hi"}, headers={"X-API-Key": "secret"})
        assert ok.status_code == 200


def test_rate_limit_returns_429(model_dir):
    with make_client(model_dir, rate_limit_per_s=0.0, rate_limit_burst=2) as c:
        codes = [c.post("/v1/predict", json={"text": f"q{i}"}).status_code for i in range(3)]
        assert codes == [200, 200, 429]


def test_hot_swap_model_version(model_dir):
    with make_client(model_dir) as c:
        assert c.get("/v1/models").json()["active"] == "v2"
        assert c.post("/v1/models/v1/load").json() == {"active": "v1"}
        r = c.post("/v1/predict", json={"text": "track my parcel"}).json()
        assert r["model_version"] == "v1"
        assert c.post("/v1/models/v9/load").status_code == 404


def test_health_ready_and_metrics(model_dir):
    with make_client(model_dir) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/readyz").json()["status"] == "ready"
        c.post("/v1/predict", json={"text": "hello"})
        m = c.get("/metrics").text
        assert "batchserve_batch_size" in m and "batchserve_requests_total" in m
