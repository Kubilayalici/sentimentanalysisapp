# Dataset

- Source: Provide your CSV path or data source here.
- Schema:
  - `text` (string): Input text for sentiment.
  - `label` (int, 0/1): Binary target (0=negative, 1=positive).
- Encoding: UTF-8. Ensure your CSV is saved as UTF-8.
- Splits: Train/test split is configurable in `config.yaml`.

Notes
- Keep personally identifiable information (PII) out of the dataset.
- Document any cleaning steps or filtering you perform.
