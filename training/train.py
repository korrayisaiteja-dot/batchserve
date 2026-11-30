"""Train the intent classifier and save it as a new model version.

    python -m training.train                 # -> models/v<N+1>
    python -m training.train --version v1    # explicit version
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "training" / "data" / "intents.csv"

# Which downstream service handles each intent.
ROUTES = {
    "order_status": "orders_service",
    "cancel_order": "orders_service",
    "change_address": "orders_service",
    "refund_request": "payments_service",
    "payment_issue": "payments_service",
    "account_login": "identity_service",
    "product_question": "catalog_rag",
    "talk_to_agent": "human_agent",
}


def build_pipeline(seed: int = 42) -> Pipeline:
    features = FeatureUnion(
        [
            # Word n-grams capture phrases like "cancel order".
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            # Character n-grams make it robust to typos ("refnd", "cancle").
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
        ]
    )
    clf = LogisticRegression(C=10.0, max_iter=2000, random_state=seed)
    return Pipeline([("features", features), ("clf", clf)])


def load_data(path: Path = DATA) -> tuple[list[str], list[str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["intent"] for r in rows]


def next_version(model_dir: Path) -> str:
    nums = [
        int(m.group(1))
        for p in model_dir.glob("v*")
        if (m := re.fullmatch(r"v(\d+)", p.name))
    ]
    return f"v{max(nums, default=0) + 1}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models"))
    ap.add_argument("--version", default=None)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    texts, labels = load_data()
    y = np.array(labels)

    # Honest estimate: stratified k-fold on held-out folds.
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof = cross_val_predict(build_pipeline(), texts, y, cv=cv)
    cv_metrics = {
        "cv_folds": args.folds,
        "cv_accuracy": round(float(accuracy_score(y, oof)), 4),
        "cv_macro_f1": round(float(f1_score(y, oof, average="macro")), 4),
        "n_examples": len(texts),
        "n_intents": len(set(labels)),
    }

    pipeline = build_pipeline().fit(texts, y)

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    version = args.version or next_version(model_dir)
    out = model_dir / version
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out / "model.joblib")
    meta = {
        "version": version,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "routes": ROUTES,
        "metrics": cv_metrics,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
