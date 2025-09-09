from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Create binary label from rating, optionally chunked")
    ap.add_argument("--csv", required=True, help="Input CSV path")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--text-column", default="text", help="Text column name")
    ap.add_argument("--rating-column", default="rating", help="Rating column name")
    ap.add_argument("--pos-threshold", type=float, default=4.0, help=">= threshold is positive (1)")
    ap.add_argument("--neg-threshold", type=float, default=2.0, help="<= threshold is negative (0)")
    ap.add_argument("--drop-neutral", action="store_true", help="Drop rows between thresholds instead of labeling")
    ap.add_argument("--chunksize", type=int, default=100_000, help="Chunk size for streaming processing")
    args = ap.parse_args()

    in_path = Path(args.csv)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    first = True
    usecols = None

    # First pass: detect columns if not present
    header_df = pd.read_csv(in_path, nrows=0)
    cols = list(header_df.columns)
    if args.text_column not in cols or args.rating_column not in cols:
        raise SystemExit(f"CSV must contain columns: {args.text_column}, {args.rating_column}")
    usecols = [args.text_column, args.rating_column]

    for chunk in pd.read_csv(in_path, usecols=usecols, chunksize=args.chunksize):
        # Coerce rating to numeric
        chunk[args.rating_column] = pd.to_numeric(chunk[args.rating_column], errors="coerce")
        # Build label according to thresholds
        pos = chunk[args.rating_column] >= args.pos_threshold
        neg = chunk[args.rating_column] <= args.neg_threshold
        if args.drop_neutral:
            mask = pos | neg
            sub = chunk.loc[mask, [args.text_column, args.rating_column]].copy()
            sub["label"] = (sub[args.rating_column] >= args.pos_threshold).astype(int)
        else:
            sub = chunk[[args.text_column, args.rating_column]].copy()
            # neutral: between thresholds -> 0 by default
            sub["label"] = (sub[args.rating_column] >= args.pos_threshold).astype(int)
        # Keep only text + label
        sub = sub.rename(columns={args.text_column: "text"})[["text", "label"]]

        sub.to_csv(out_path, mode="w" if first else "a", index=False, header=first)
        first = False

    print(str(out_path))


if __name__ == "__main__":
    main()
