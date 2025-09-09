# Training & Evaluation

## Quickstart

1) Install deps: `pip install -r requirements.txt`
2) Check config: `config.yaml`
3) Train: `python scripts/train.py`
4) Evaluate: `python scripts/eval.py`
5) Predict: `python scripts/predict.py --text "Harika bir ürün!"`

## Config

`config.yaml` controls:

- `data.csv_path`: Path to CSV (UTF-8)
- `data.text_column`: Text column name
- `data.label_column`: Label column name (0/1)
- `train.test_size`: Test split ratio
- `train.random_state`: Seed
- `features.tfidf.max_features`: Vocabulary size
- `features.tfidf.ngram_range`: e.g., [1, 2]
- `model.name`: `logreg|rf|knn`

## Outputs

- Models: `models/{timestamp}_{model}.joblib` and `models/latest_{model}.joblib`
- Metrics: `models/metrics_{timestamp}_{model}.json`

## Notes

- For NLTK stopwords, run once:
  ```python
  import nltk; nltk.download('stopwords')
  ```
- Extend `app/preprocessing.py` for advanced cleaning.
