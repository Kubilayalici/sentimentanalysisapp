from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services import load_model, predict_text


def main():
    path = load_model('logreg', 'models/latest_logreg.joblib')
    label, proba = predict_text('logreg', 'Harika bir ürün, bayıldım!')
    print({'loaded': path, 'label': label, 'proba': proba})


if __name__ == '__main__':
    main()

