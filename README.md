# Sentiment Analysis App (FastAPI)

Bu sürüm, eski Tkinter GUI yerine modern bir FastAPI tabanlı web servis ve basit bir web arayüzü içerir. Ayrıca, yeniden üretilebilir eğitim ve değerlendirme için script’ler, veri/model klasörleri ve dokümantasyon eklendi.

## Özellikler
- CSV yükleme (metin sütunu seçimi)
- TF‑IDF tabanlı metin vektörleştirme (1–2 gram)
- Logistic Regression / RandomForest / KNN ile eğitim ve doğruluk raporu
- Tek metin üzerinden tahmin
- Kelime bulutu ve en sık kelimeler görselleştirmeleri
- Script’lerle model kaydetme/yükleme ve değerlendirme

## Gereksinimler
```
pip install -r requirements.txt
```

CSV, metin sütununun yanında ikili hedef sütunu `label` (0/1) içermelidir. Dosya kodlaması UTF‑8 olmalıdır.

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

## Script’lerle Eğitim / Değerlendirme

1) Konfigürasyon: `config.yaml`
2) Örnek veri: `data/sample.csv`

Eğitim:
```
python scripts/train.py --config config.yaml
```
Çıkışlar: `models/{timestamp}_{model}.joblib`, `models/latest_{model}.joblib`, `models/metrics_{timestamp}_{model}.json`

Değerlendirme:
```
python scripts/eval.py --model models/latest_logreg.joblib --csv data/sample.csv --text-column text --label-column label
```

Tek metin tahmin:
```
python scripts/predict.py --text "Harika bir ürün!"
```

## Dokümantasyon
- `docs/DATASET.md`: Veri kaynağı, şema ve notlar
- `docs/MODEL_CARD.md`: Model kartı ve sınırlamalar
- `docs/TRAINING.md`: Eğitim ve değerlendirme yönergeleri

## Notlar
- API içinde veri ve modeller bellek içinde tutulur. Kalıcılık için yukarıdaki script’leri kullanın.
- İsteğe bağlı stopwords için NLTK kullanılabilir. Gerekirse bir kez: `python -c "import nltk; nltk.download('stopwords')"`
