from __future__ import annotations

from typing import Iterable, Optional

import re
import pandas as pd

_WS_RE = re.compile(r"\s+")


def normalize_text(s: str, turkish: bool = True) -> str:
    # Basic normalization: lowercase, collapse whitespace, strip
    # str.lower() "I" harfini "i" yapıyor ve "İ" harfini "i̇" olarak bozuyor; Türkçe için önce bunları çeviriyoruz
    if turkish:
        s = s.replace("I", "ı").replace("İ", "i")
    s = s.lower()
    s = _WS_RE.sub(" ", s)
    return s.strip()


def basic_preprocess(series: pd.Series, use_stopwords: bool = False, language: str = "turkish") -> pd.Series:
    # Minimal preprocessing. Optionally remove stopwords if NLTK is available.
    series = series.astype(str).map(lambda x: normalize_text(x, turkish=(language == "turkish")))
    if use_stopwords:
        try:
            from nltk.corpus import stopwords  # type: ignore

            stops: set[str] = set(stopwords.words(language))
            return series.map(lambda x: " ".join(t for t in x.split() if t not in stops))
        except Exception:
            # Fallback silently if NLTK is not present or stopwords missing
            return series
    return series

