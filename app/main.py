from __future__ import annotations

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.cors import CORSMiddleware

import io
import matplotlib
# Use non-interactive backend for server environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from pathlib import Path

from .schemas import (
    UploadResponse,
    TrainRequest,
    TrainResponse,
    PredictRequest,
    PredictResponse,
    SaveModelRequest,
    SaveModelResponse,
    LoadModelRequest,
    LoadModelResponse,
)
from .state import STATE
from .services import (
    load_dataframe_from_csv_bytes,
    set_dataset,
    train_model,
    predict_text,
    save_model,
    load_model,
)

app = FastAPI(title="Sentiment Analysis App", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Use absolute path for static directory
ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    index_path = STATIC_DIR / "index.html"
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/upload", response_model=UploadResponse)
async def upload(csv: UploadFile = File(...), text_column: str = Form(...)):
    try:
        content = await csv.read()
        df = load_dataframe_from_csv_bytes(content)
        rows, cols = set_dataset(df, text_column)
        return UploadResponse(rows=rows, cols=cols, text_column=text_column)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/train", response_model=TrainResponse)
def train(req: TrainRequest):
    try:
        name, acc = train_model(req.model, req.test_size, req.random_state)
        saved_path = None
        if req.save:
            saved_path = save_model(req.model, req.save_path)
        return TrainResponse(model=name, accuracy=acc, saved_path=saved_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        label, proba = predict_text(req.model, req.text)
        return PredictResponse(label=label, proba=proba)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/wordcloud")
def wordcloud():
    if STATE.df is None or STATE.text_column is None:
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    text_blob = " ".join(STATE.df[STATE.text_column].astype(str).tolist())
    wc = WordCloud(width=800, height=400, background_color="white").generate(text_blob)
    img_bytes = io.BytesIO()
    wc.to_image().save(img_bytes, format="PNG")
    img_bytes.seek(0)
    return StreamingResponse(img_bytes, media_type="image/png")


@app.get("/api/barplot")
def barplot(top_k: int = 20):
    if STATE.df is None or STATE.text_column is None:
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    # naive token frequency
    import collections
    tokens = []
    for t in STATE.df[STATE.text_column].astype(str):
        tokens.extend(t.split())
    counter = collections.Counter(tokens)
    top = counter.most_common(top_k)
    words, counts = zip(*top) if top else ([], [])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(words, counts)
    # Ensure ticks align with labels to avoid warnings
    ax.set_xticks(range(len(words)))
    ax.set_xticklabels(words, rotation=45, ha="right")
    ax.set_title("Top token frequencies")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


@app.post("/api/save_model", response_model=SaveModelResponse)
def api_save_model(req: SaveModelRequest):
    try:
        path = save_model(req.model, req.path)
        return SaveModelResponse(path=path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/load_model", response_model=LoadModelResponse)
def api_load_model(req: LoadModelRequest):
    try:
        path = load_model(req.model, req.path)
        return LoadModelResponse(model=req.model, path=path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/reset")
def api_reset():
    STATE.clear()
    return {"status": "reset"}
