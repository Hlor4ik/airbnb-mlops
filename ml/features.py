import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_data(raw):
    """Подготовка признаков и целевой цены."""
    required = FEATURES + ["price", "listing_id"]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Не найдены столбцы: {missing}")
    frame = raw[required].copy()
    price = frame["price"].astype(str).str.replace(r"[$,]", "", regex=True)
    frame["price"] = pd.to_numeric(price, errors="coerce")
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan)
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    valid = np.isfinite(frame["price"]) & (frame["price"] > 0) & frame["listing_id"].notna()
    frame = frame.loc[valid].reset_index(drop=True)
    if frame["listing_id"].nunique() < 2:
        raise ValueError("Для разделения нужны хотя бы два разных объявления")
    return frame


def split_data(frame):
    """Снимки одного объявления должны оставаться в одной выборке."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(frame, groups=frame["listing_id"]))
    train, test = frame.iloc[train_idx], frame.iloc[test_idx]
    assert set(train["listing_id"]).isdisjoint(test["listing_id"])
    return train[FEATURES], test[FEATURES], train["price"], test["price"]


def build_preprocessor():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


def build_regressor():
    # Логарифм цены уменьшает влияние дорогих объектов при обучении.
    forest = RandomForestRegressor(
        n_estimators=120, max_depth=18, min_samples_leaf=2,
        max_features=0.8, random_state=RANDOM_STATE, n_jobs=2,
    )
    return TransformedTargetRegressor(regressor=forest, func=np.log1p, inverse_func=np.expm1)


def regression_metrics(y_true, prediction):
    return {
        "MAE": float(mean_absolute_error(y_true, prediction)),
        "RMSE": float(root_mean_squared_error(y_true, prediction)),
        "R2": float(r2_score(y_true, prediction)),
    }
