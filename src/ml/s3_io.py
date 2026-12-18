import io
import json
import boto3
import joblib
import pandas as pd


def get_s3_client():
    return boto3.client("s3", region_name="eu-north-1")


def read_csv(bucket, key):
    response = get_s3_client().get_object(Bucket=bucket, Key=key)

    with response["Body"] as body:
        return pd.read_csv(body)


def save_model(model, bucket, key):
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)

    get_s3_client().upload_fileobj(buffer, bucket, key)


def save_json(data, bucket, key):
    get_s3_client().put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(data, indent=2).encode("utf-8"),
        ContentType="application/json"
    )