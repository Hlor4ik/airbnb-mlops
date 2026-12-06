import pickle
from pathlib import Path

from sklearn.pipeline import Pipeline

from ml.features import build_preprocessor, build_regressor


def build_pipeline():
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", build_regressor()),
    ])


def save_pipeline(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(model, file)


def load_pipeline(path):
    with Path(path).open("rb") as file:
        return pickle.load(file)
