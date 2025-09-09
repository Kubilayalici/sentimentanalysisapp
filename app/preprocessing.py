from __future__ import annotations

from typing import Iterable, Optional

import re
import pandas as pd

_WS_RE = re.compile(r"\s+")


def normalize_text(s: str) -> str:
    # Basic normalization: lowercase, collapse whitespace, strip
    s = s.lower()
    s = _WS_RE.sub(" ", s)
    return s.strip()


def basic_preprocess(series: pd.Series, use_stopwords: bool = False, language: str = "turkish") -> pd.Series:
    # Minimal preprocessing. Optionally remove stopwords if NLTK is available.
    series = series.astype(str).map(normalize_text)
    if use_stopwords:
        try:
            from nltk.corpus import stopwords  # type: ignore

            stops: set[str] = set(stopwords.words(language))
            return series.map(lambda x: " ".join(t for t in x.split() if t not in stops))
        except Exception:
            # Fallback silently if NLTK is not present or stopwords missing
            return series
    return series

