from __future__ import annotations

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    rows: int
    cols: int
    text_column: str


class TrainRequest(BaseModel):
    model: str = Field(default="logreg", description="One of: logreg, rf, knn")
    test_size: float = 0.2
    random_state: int = 42


class TrainResponse(BaseModel):
    model: str
    accuracy: float


class PredictRequest(BaseModel):
    text: str
    model: str = Field(default="logreg", description="Model to use for prediction")


class PredictResponse(BaseModel):
    label: int
    proba: float | None = None

