from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys
from typing import Tuple

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.preprocessing import basic_preprocess


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(name: str, max_features: int, ngram_range: Tuple[int, int]):
    vec = TfidfVectorizer(max_features=max_features, ngram_range=tuple(ngram_range))
    if name == "logreg":
        clf = LogisticRegression(max_iter=200)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, random_state=42)
    elif name == "knn":
        clf = KNeighborsClassifier(n_neighbors=5)
    else:
        raise ValueError("model must be one of: logreg, rf, knn")
    return make_pipeline(vec, clf)


def main():
    ap = argparse.ArgumentParser(description="Train sentiment model from CSV")
    ap.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    ap.add_argument("--limit", type=int, default=None, help="Optional row limit for quick runs")
    args = ap.parse_args()

    cfg = load_config(args.config)

    csv_path = Path(cfg["data"]["csv_path"]).resolve()
    text_col = cfg["data"]["text_column"]
    label_col = cfg["data"]["label_column"]
    test_size = float(cfg["train"]["test_size"])
    random_state = int(cfg["train"]["random_state"])
    tfidf_cfg = cfg["features"]["tfidf"]
    model_name = cfg["model"]["name"]

    df = pd.read_csv(csv_path)
    if text_col not in df.columns or label_col not in df.columns:
        raise SystemExit(f"CSV must contain columns: {text_col}, {label_col}")

    df[text_col] = basic_preprocess(df[text_col], use_stopwords=bool(tfidf_cfg.get("use_stopwords", False)))

    if args.limit is not None:
        df = df.head(args.limit)

    X = df[text_col]
    y = df[label_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipe = build_model(model_name, int(tfidf_cfg["max_features"]), tuple(tfidf_cfg["ngram_range"]))
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True)

    ts = int(time.time())
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{ts}_{model_name}.joblib"
    latest_path = models_dir / f"latest_{model_name}.joblib"
    joblib.dump(pipe, model_path)
    joblib.dump(pipe, latest_path)

    metrics = {"accuracy": acc, "classification_report": report, "model": model_name, "timestamp": ts}
    metrics_path = models_dir / f"metrics_{ts}_{model_name}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "model_path": str(model_path),
        "latest_path": str(latest_path),
        "metrics_path": str(metrics_path),
        "accuracy": acc
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
