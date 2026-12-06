import os
import pickle
import tempfile
from pathlib import Path

from sklearn.pipeline import Pipeline

from ml.features import build_preprocessor, build_regressor


def build_pipeline():
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", build_regressor()),
    ])


def save_pipeline(model, path):
    """Замена файла только после завершения записи модели."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_pipeline(path):
    with Path(path).open("rb") as file:
        model = pickle.load(file)
    if not isinstance(model, Pipeline) or set(model.named_steps) != {"preprocessor", "model"}:
        raise ValueError("Ожидался Pipeline с предобработкой и моделью")
    return model
