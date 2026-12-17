from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing import normalize_text

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample.csv"
client = TestClient(app)


def test_normalize_turkish_letters():
    assert normalize_text("IŞIK İzmir") == "ışık izmir"


def test_index_and_health():
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_train_predict():
    with open(SAMPLE, "rb") as f:
        r = client.post("/api/upload", files={"csv": ("sample.csv", f, "text/csv")}, data={"text_column": "text"})
    assert r.status_code == 200, r.text
    assert r.json()["rows"] == 48

    r = client.post("/api/train", json={"model": "logreg", "test_size": 0.25})
    assert r.status_code == 200, r.text
    assert 0.0 <= r.json()["accuracy"] <= 1.0

    r = client.post("/api/predict", json={"text": "Ürün kırık geldi, hiç memnun değilim", "model": "logreg"})
    assert r.status_code == 200, r.text
    assert r.json()["label"] in (0, 1)

    assert client.get("/api/wordcloud").headers["content-type"] == "image/png"
    assert client.get("/api/barplot").headers["content-type"] == "image/png"


def test_predict_without_training_returns_400():
    r = client.post("/api/predict", json={"text": "deneme", "model": "knn"})
    assert r.status_code == 400
