from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.preprocessing import basic_preprocess


def main():
    ap = argparse.ArgumentParser(description="Evaluate a saved model")
    ap.add_argument("--model", required=True, help="Path to saved joblib model")
    ap.add_argument("--csv", required=True, help="Path to CSV for evaluation")
    ap.add_argument("--text-column", required=True)
    ap.add_argument("--label-column", required=True)
    ap.add_argument("--use-stopwords", action="store_true")
    args = ap.parse_args()

    model_path = Path(args.model)
    df = pd.read_csv(args.csv)
    if args.text_column not in df.columns or args.label_column not in df.columns:
        raise SystemExit("CSV missing required columns")

    df[args.text_column] = basic_preprocess(df[args.text_column], use_stopwords=args.use_stopwords)

    pipe = joblib.load(model_path)
    y_true = df[args.label_column].astype(int)
    y_pred = pipe.predict(df[args.text_column])

    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(y_true, y_pred, output_dict=True)
    print(json.dumps({"accuracy": acc, "classification_report": report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
