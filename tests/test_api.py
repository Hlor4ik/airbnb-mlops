from fastapi.testclient import TestClient
import pytest

from ml.features import FEATURES
from ml.model import save_pipeline


def test_predict(monkeypatch, tmp_path, pipeline, listings):
    path = tmp_path / "model.pkl"
    save_pipeline(pipeline, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    from api import app

    sample = listings.loc[[0, 2], FEATURES]
    with TestClient(app) as client:
        response = client.post("/predict", json={"instances": sample.to_dict("records")})
        invalid = client.post("/predict", json={"instances": []})

    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert response.json()["predictions"] == pytest.approx(pipeline.predict(sample).tolist())
    assert invalid.status_code == 422
