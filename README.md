# Sentiment Analysis App (FastAPI)

Bu sürüm, eski Tkinter GUI yerine modern bir FastAPI tabanlı web servis ve basit bir web arayüzü içerir.

## Özellikler
- CSV yükleme (metin sütunu seçimi)
- TF‑IDF tabanlı metin vektörleştirme
- LogReg / RandomForest / KNN ile eğitim ve doğruluk raporu
- Tek metin üzerinden tahmin
- Wordcloud ve en sık kelimeler görselleştirmeleri

## Gereksinimler
```
pip install -r requirements.txt
```

CSV, metin sütununun yanında ikili hedef sütunu `label` (0/1) içermelidir.

## Çalıştırma
Geliştirme sunucusu:
```
uvicorn app.main:app --reload --port 8000 --app-dir .
```

Arayüz: http://localhost:8000/

API uçları:
- `POST /api/upload` (multipart): alanlar `csv` (dosya), `text_column`
- `POST /api/train`: `{ "model": "logreg|rf|knn", "test_size": 0.2 }`
- `POST /api/predict`: `{ "text": "...", "model": "logreg|rf|knn" }`
- `GET /api/wordcloud`, `GET /api/barplot`

## Notlar
- Model ve veri sunucu belleğinde tutulur; kalıcılık istenirse `joblib` ile disk kaydı eklenebilir.
- Gelişmiş metin ön işleme (stopwords, lemmatization) için NLTK/Trankit entegrasyonu eklenebilir.

