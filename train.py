import json
import os
from pathlib import Path

from sklearn.dummy import DummyRegressor

from ml.data import read_s3_csv
from ml.features import prepare_data, regression_metrics, split_data
from ml.model import build_pipeline, save_pipeline


def main():
    frame = prepare_data(read_s3_csv())
    X_train, X_test, y_train, y_test = split_data(frame)
    model = build_pipeline()
    model.fit(X_train, y_train)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    metrics = {
        "median_baseline": regression_metrics(y_test, baseline.predict(X_test)),
        "pipeline": regression_metrics(y_test, model.predict(X_test)),
    }
    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    save_pipeline(model, model_path)
    model_path.with_name("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()
