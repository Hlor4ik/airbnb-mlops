import numpy as np

from ml.features import FEATURES, NUMERIC_FEATURES
from ml.model import load_pipeline, save_pipeline


def test_missing_values_and_new_category(pipeline, listings):
    sample = listings.loc[:1, FEATURES].copy()
    sample["beds"] = np.nan
    sample["room_type"] = ["Shared room", np.nan]

    transformed = pipeline.named_steps["preprocessor"].transform(sample)
    assert np.isfinite(transformed).all()
    assert (transformed[:, NUMERIC_FEATURES.index("beds")] == 2.5).all()
    predictions = pipeline.predict(sample)
    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()


def test_save_and_load(tmp_path, pipeline, listings):
    path = tmp_path / "model.pkl"
    expected = pipeline.predict(listings[FEATURES])
    save_pipeline(pipeline, path)
    restored = load_pipeline(path)
    np.testing.assert_allclose(restored.predict(listings[FEATURES]), expected)
