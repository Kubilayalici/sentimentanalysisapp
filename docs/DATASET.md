# Dataset

- `data/sample.csv`: 48 short Turkish product reviews (24 positive, 24 negative) written for this repo to test the app end to end. It is far too small to judge model quality.
- For real use, train on a labelled review set such as e-commerce reviews with star ratings. `scripts/prepare_labels.py` turns a rating column into a 0/1 label (>= 4 positive, <= 2 negative, optional `--drop-neutral`).

Schema:

- `text` (string): review text
- `label` (int): 1 = positive, 0 = negative

The file must be UTF-8. Remove names, phone numbers and other personal data before training.
