from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class AppState:
    df: Optional[pd.DataFrame] = None
    text_column: Optional[str] = None
    vectorizer: Optional[TfidfVectorizer] = None
    models: Dict[str, BaseEstimator] = field(default_factory=dict)

    def clear(self) -> None:
        self.df = None
        self.text_column = None
        self.vectorizer = None
        self.models.clear()


STATE = AppState()

