import pandas as pd
import pytest

from ml.features import FEATURES, prepare_data
from ml.model import build_pipeline


@pytest.fixture
def listings():
    rows = [
        ["01", "$1,200.00", 52.37, 4.89, 4, 2, 2, 3, 2, "West", "House", "Entire home"],
        ["01", "980", 52.37, 4.89, 4, 2, 2, 3, 3, "West", "House", "Entire home"],
        ["02", "80", 52.39, 4.90, 1, 1, 1, 1, 1, "East", "Flat", "Private room"],
        ["03", "125", 52.32, 4.91, 2, 1, 1, 2, 3, "East", "Flat", "Entire home"],
    ]
    return pd.DataFrame(rows, columns=["listing_id", "price", *FEATURES])


@pytest.fixture
def pipeline(listings):
    data = prepare_data(listings)
    model = build_pipeline()
    model.set_params(
        model__regressor__n_estimators=5,
        model__regressor__min_samples_leaf=1,
        model__regressor__n_jobs=1,
    )
    return model.fit(data[FEATURES], data["price"])
