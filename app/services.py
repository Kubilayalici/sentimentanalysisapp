from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

from .state import STATE
from .preprocessing import basic_preprocess as pp_basic
from pathlib import Path
import joblib


def load_dataframe_from_csv_bytes(csv_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO

    return pd.read_csv(BytesIO(csv_bytes))


def basic_preprocess(text_series: pd.Series) -> pd.Series:
    # Backward-compatible wrapper around new preprocessing module
    return pp_basic(text_series, use_stopwords=False)


def set_dataset(df: pd.DataFrame, text_column: str) -> Tuple[int, int]:
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in CSV")
    df = df.copy()
    df[text_column] = basic_preprocess(df[text_column])
    STATE.df = df
    STATE.text_column = text_column
    # reset any previously trained models
    STATE.vectorizer = None
    STATE.models.clear()
    return df.shape


def train_model(model_name: str, test_size: float = 0.2, random_state: int = 42) -> Tuple[str, float]:
    if STATE.df is None or STATE.text_column is None:
        raise RuntimeError("No dataset loaded. Upload a CSV first.")

    # Expect a binary label column named 'label' (0/1). Fall back to heuristic if missing.
    if "label" not in STATE.df.columns:
        raise RuntimeError("CSV must contain a 'label' column with binary targets (0/1).")

    X = STATE.df[STATE.text_column]
    y = STATE.df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))

    if model_name == "logreg":
        clf = LogisticRegression(max_iter=200)
    elif model_name == "rf":
        clf = RandomForestClassifier(n_estimators=300, random_state=random_state)
    elif model_name == "knn":
        clf = KNeighborsClassifier(n_neighbors=5)
    else:
        raise ValueError("model must be one of: logreg, rf, knn")

    pipe = make_pipeline(vectorizer, clf)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))

    # Store trained artifacts
    STATE.vectorizer = vectorizer
    STATE.models[model_name] = pipe

    return model_name, acc


def predict_text(model_name: str, text: str) -> Tuple[int, float | None]:
    if model_name not in STATE.models:
        raise RuntimeError(f"Model '{model_name}' not trained. Train it first.")

    pipe = STATE.models[model_name]
    # Apply same basic preprocessing as training to avoid train/infer mismatch
    processed = basic_preprocess(pd.Series([text]))
    label = int(pipe.predict(processed)[0])

    proba = None
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(processed)[0]
        proba = float(np.max(probs))

    return label, proba


def save_model(model_name: str, dest_path: str | None = None) -> str:
    if model_name not in STATE.models:
        raise RuntimeError(f"Model '{model_name}' not trained. Train it first.")
    pipe = STATE.models[model_name]
    path = Path(dest_path) if dest_path else Path("models") / f"latest_{model_name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return str(path)


def load_model(model_name: str, src_path: str) -> str:
    path = Path(src_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {src_path}")
    pipe = joblib.load(path)
    STATE.models[model_name] = pipe
    return str(path)

