from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib



def main():
    ap = argparse.ArgumentParser(description="Predict sentiment for a given text")
    ap.add_argument("--model", default="models/latest_logreg.joblib", help="Path to saved joblib model")
    ap.add_argument("--text", required=True, help="Text to classify")
    ap.add_argument("--use-stopwords", action="store_true", help="Apply stopwords during normalization (matches training if used)")
    args = ap.parse_args()

    # Normalize text the same way as in training
    try:
        from app.preprocessing import basic_preprocess  # type: ignore
        normalized = basic_preprocess(pd_series := __import__("pandas").Series([args.text]), use_stopwords=args.use_stopwords)
        processed_text = normalized.iloc[0]
    except Exception:
        # Fallback to raw text if preprocessing unavailable
        processed_text = args.text

    pipe = joblib.load(Path(args.model))
    label = int(pipe.predict([processed_text])[0])
    proba = None
    if hasattr(pipe, "predict_proba"):
        import numpy as np
        proba = float(np.max(pipe.predict_proba([processed_text])[0]))

    print(json.dumps({"label": label, "proba": proba}, ensure_ascii=False))


if __name__ == "__main__":
    main()

