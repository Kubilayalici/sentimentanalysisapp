# Sentiment Analysis App (FastAPI)

A small web service that trains a sentiment classifier on your own CSV of reviews and predicts whether a new text is positive or negative. Built for Turkish text but works with any language.

The first version was a Tkinter desktop app; it was replaced with a FastAPI service, a simple web page and scripts for repeatable training.

## What it does

- Upload a CSV and choose the text column (`label` column with 0/1 is required for training)
- TF-IDF (1-2 grams) + Logistic Regression, Random Forest or KNN
- Accuracy on a held-out split, single-text prediction with probability
- Word cloud and top-token bar chart of the uploaded data
- Save / load trained models (`joblib`)

Preprocessing lowercases with Turkish rules (`I` -> `ı`, `İ` -> `i`), which plain `str.lower()` gets wrong, and collapses whitespace. NLTK stopword removal is optional (`use_stopwords` in `config.yaml`).

## Run the web app

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. Try it with `data/sample.csv` and text column `text`.

API:

| Method | Endpoint | Body |
|---|---|---|
| POST | `/api/upload` | multipart: `csv` file, `text_column` |
| POST | `/api/train` | `{"model": "logreg", "test_size": 0.2}` |
| POST | `/api/predict` | `{"text": "...", "model": "logreg"}` |
| POST | `/api/save_model`, `/api/load_model` | `{"model": "logreg", "path": "..."}` |
| GET | `/api/wordcloud`, `/api/barplot` | |

Models trained through the API are kept in memory until the server restarts; use the save endpoint or the scripts below to keep them.

## Train from the command line

```bash
python scripts/train.py --config config.yaml
python scripts/eval.py --model models/latest_logreg.joblib --csv data/sample.csv --text-column text --label-column label
python scripts/predict.py --text "Harika bir ürün!"
```

`train.py` writes `models/<timestamp>_<model>.joblib`, `models/latest_<model>.joblib` and a metrics JSON with the classification report.

To build labels from star ratings:

```bash
python scripts/prepare_labels.py --csv reviews.csv --out data/labelled.csv --text-column review --rating-column rating --drop-neutral
```

## Tests

```bash
python -m pytest -q
```

The tests upload the sample file, train a model, predict, and check the chart endpoints.

## Docs

- `docs/DATASET.md`: data format and the sample file
- `docs/MODEL_CARD.md`: model details and limitations
- `docs/TRAINING.md`: config options

The sample data is only 48 rows, so the accuracy it reports is not meaningful; train on a real labelled dataset before using the predictions.
