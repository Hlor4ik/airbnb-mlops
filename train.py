import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyRegressor

from ml.data import DEFAULT_BUCKET, DEFAULT_KEY, read_s3_csv
from ml.features import prepare_data, regression_metrics, split_data
from ml.model import build_pipeline, load_pipeline, save_pipeline


def main():
    raw = read_s3_csv()
    frame = prepare_data(raw)
    X_train, X_test, y_train, y_test = split_data(frame)
    model = build_pipeline()
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    if not np.isfinite(prediction).all():
        raise ValueError("Модель вернула нечисловые предсказания")
    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    save_pipeline(model, model_path)
    restored_prediction = load_pipeline(model_path).predict(X_test)
    np.testing.assert_allclose(prediction, restored_prediction, rtol=1e-12, atol=1e-10)
    report = {
        "source": {
            "bucket": os.getenv("S3_BUCKET", DEFAULT_BUCKET),
            "key": os.getenv("S3_KEY", DEFAULT_KEY),
            "snapshots": sorted(raw["snapshot_date"].unique().tolist()) if "snapshot_date" in raw else [],
        },
        "source_rows": len(raw), "usable_rows": len(frame),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "split": "GroupShuffleSplit по listing_id, test_size=0.2, seed=42",
        "listing_overlap": len(set(frame.loc[X_train.index, "listing_id"]) & set(frame.loc[X_test.index, "listing_id"])),
        "metrics": {
            "median_baseline": regression_metrics(y_test, baseline.predict(X_test)),
            "pipeline": regression_metrics(y_test, prediction),
        },
        "pickle_predictions_match": True,
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ["scikit-learn", "numpy", "pandas", "boto3"]},
    }
    model_path.with_name("metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()
