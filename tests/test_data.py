from io import BytesIO
from unittest.mock import Mock

import pandas as pd

from ml.data import read_s3_csv
from ml.features import prepare_data, split_data


def test_read_s3(monkeypatch, listings):
    body = BytesIO(listings.to_csv(index=False).encode())
    client = Mock()
    client.get_object.return_value = {"Body": body}
    monkeypatch.setattr("ml.data.boto3.client", Mock(return_value=client))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("S3_BUCKET", "bucket")
    monkeypatch.setenv("S3_KEY", "data/listings.csv")

    data = read_s3_csv()

    client.get_object.assert_called_once_with(Bucket="bucket", Key="data/listings.csv")
    assert data["listing_id"].tolist() == ["01", "01", "02", "03"]
    assert body.closed
    client.close.assert_called_once()


def test_prepare_data(listings):
    invalid = listings.assign(price=[0, -1, "unknown", None])
    raw = pd.concat([listings, invalid], ignore_index=True)
    raw["beds"] = raw["beds"].astype(float)
    raw.loc[1, "beds"] = float("inf")
    raw.loc[2, "listing_id"] = None

    data = prepare_data(raw)

    assert data["price"].tolist() == [1200, 980, 125]
    assert pd.isna(data.loc[1, "beds"])


def test_listings_do_not_overlap(listings):
    data = prepare_data(listings)
    train, test, _, _ = split_data(data)
    train_ids = set(data.loc[train.index, "listing_id"])
    test_ids = set(data.loc[test.index, "listing_id"])
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == set(data["listing_id"])
