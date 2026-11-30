"""Versioned model registry with hot swapping.

Layout on disk::

    models/
      v1/
        model.joblib   # sklearn Pipeline (vectoriser + classifier)
        meta.json      # {"version": "v1", "routes": {...}, "metrics": {...}}
      v2/
        ...

The registry loads the newest version at startup. ``load(version)`` swaps the
active model in place; in-flight batches finish on the old model and the next
batch uses the new one, so there is no downtime.
"""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import joblib
import numpy as np


@dataclass(frozen=True)
class Prediction:
    intent: str
    confidence: float
    route: str
    model_version: str
    top_k: list[tuple[str, float]]


def _version_key(name: str) -> tuple[int, str]:
    m = re.fullmatch(r"v(\d+)", name)
    return (int(m.group(1)) if m else -1, name)


class LoadedModel:
    def __init__(self, version: str, pipeline: Any, meta: dict[str, Any]) -> None:
        self.version = version
        self.pipeline = pipeline
        self.meta = meta
        self.routes: dict[str, str] = meta.get("routes", {})
        self.classes: list[str] = [str(c) for c in pipeline.classes_]

    def predict_batch(
        self, texts: Sequence[str], min_confidence: float, fallback_route: str, k: int = 3
    ) -> list[Prediction]:
        probs = self.pipeline.predict_proba(list(texts))  # one vectorised call
        k = min(k, len(self.classes))
        top_idx = np.argsort(-probs, axis=1)[:, :k]
        out: list[Prediction] = []
        for row, idx in zip(probs, top_idx, strict=True):
            best = self.classes[idx[0]]
            conf = float(row[idx[0]])
            confident = conf >= min_confidence
            route = self.routes.get(best, fallback_route) if confident else fallback_route
            out.append(
                Prediction(
                    intent=best,
                    confidence=round(conf, 4),
                    route=route,
                    model_version=self.version,
                    top_k=[(self.classes[i], round(float(row[i]), 4)) for i in idx],
                )
            )
        return out


class ModelRegistry:
    FALLBACK_ROUTE = "human_agent"

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self._lock = RLock()
        self._active: LoadedModel | None = None

    def available(self) -> list[str]:
        if not self.model_dir.exists():
            return []
        names = [p.name for p in self.model_dir.iterdir() if (p / "model.joblib").exists()]
        return sorted(names, key=_version_key)

    def load(self, version: str | None = None) -> LoadedModel:
        versions = self.available()
        if not versions:
            raise FileNotFoundError(
                f"no models in {self.model_dir}/ - run `python -m training.train` first"
            )
        version = version or versions[-1]
        if version not in versions:
            raise KeyError(f"unknown model version {version!r}; have {versions}")
        path = self.model_dir / version
        pipeline = joblib.load(path / "model.joblib")
        meta = json.loads((path / "meta.json").read_text()) if (path / "meta.json").exists() else {}
        model = LoadedModel(version, pipeline, meta)
        with self._lock:
            self._active = model
        return model

    @property
    def active(self) -> LoadedModel:
        with self._lock:
            if self._active is None:
                raise RuntimeError("no model loaded")
            return self._active
