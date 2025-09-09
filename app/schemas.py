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
    save: bool = Field(default=False, description="Save trained model to disk")
    save_path: str | None = Field(default=None, description="Custom save path for model")


class TrainResponse(BaseModel):
    model: str
    accuracy: float
    saved_path: str | None = None


class PredictRequest(BaseModel):
    text: str
    model: str = Field(default="logreg", description="Model to use for prediction")


class PredictResponse(BaseModel):
    label: int
    proba: float | None = None


class SaveModelRequest(BaseModel):
    model: str = Field(default="logreg", description="Model key in memory")
    path: str | None = Field(default=None, description="Destination path; defaults to models/latest_{model}.joblib")


class SaveModelResponse(BaseModel):
    path: str


class LoadModelRequest(BaseModel):
    model: str = Field(default="logreg", description="Key to store the loaded pipeline under")
    path: str = Field(description="Source .joblib path")


class LoadModelResponse(BaseModel):
    model: str
    path: str

