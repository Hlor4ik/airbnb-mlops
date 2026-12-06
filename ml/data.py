import os

import boto3
import pandas as pd
from botocore.config import Config

DEFAULT_BUCKET = "mlops26-course-bucket"
DEFAULT_KEY = "prepared/listings.csv"


def read_s3_csv():
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        config=Config(connect_timeout=10, read_timeout=60, retries={"max_attempts": 2}),
    )
    try:
        response = client.get_object(
            Bucket=os.getenv("S3_BUCKET", DEFAULT_BUCKET),
            Key=os.getenv("S3_KEY", DEFAULT_KEY),
        )
        with response["Body"] as body:
            return pd.read_csv(body, dtype={"id": str, "listing_id": str})
    finally:
        client.close()
