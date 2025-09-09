from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib


def main():
    ap = argparse.ArgumentParser(description="Predict sentiment for a given text")
    ap.add_argument("--model", default="models/latest_logreg.joblib", help="Path to saved joblib model")
    ap.add_argument("--text", required=True, help="Text to classify")
    args = ap.parse_args()

    pipe = joblib.load(Path(args.model))
    label = int(pipe.predict([args.text])[0])
    proba = None
    if hasattr(pipe, "predict_proba"):
        import numpy as np

        proba = float(np.max(pipe.predict_proba([args.text])[0]))

    print(json.dumps({"label": label, "proba": proba}, ensure_ascii=False))


if __name__ == "__main__":
    main()

