# Model Card

- Task: Binary sentiment classification
- Input: Text (Turkish supported)
- Features: TF-IDF (1–2 gram), max_features configurable
- Models: Logistic Regression, Random Forest, KNN
- Metrics: Accuracy (default); optionally precision/recall/F1
- Training data: See `docs/DATASET.md`
- Limitations: Simple preprocessing; may underperform on slang/emoji/typos
- Ethical: Avoid sensitive attributes as features; document data sources
- Versioning: Models saved under `models/` with timestamp and `latest_*.joblib`
