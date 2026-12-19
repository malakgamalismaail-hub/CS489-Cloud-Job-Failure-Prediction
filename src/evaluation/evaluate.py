"""Score the frozen test split on EC2 with Malak's saved pipelines."""
import argparse
import hashlib
import io
import json
import platform
from pathlib import Path
from time import perf_counter

import boto3
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

from validate_dataset import EXPECTED, FEATURES, TARGET, validate

RUN = "ec2-expanded-48h-20261218T234124Z"
THRESHOLDS = {"baseline": 0.7999999999999999, "proposed": 0.2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="cs489project")
    parser.add_argument("--dataset-prefix", default=f"processed/{RUN}")
    parser.add_argument("--model-prefix", default=f"artifacts/ml/{RUN}")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--local-output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output_prefix.startswith("results/") or args.output_prefix.endswith("/"):
        parser.error("Use a new results/ prefix without a trailing slash")
    session = boto3.Session(region_name="eu-north-1")
    credentials = session.get_credentials()
    if credentials is None or credentials.method != "iam-role":
        raise RuntimeError("Run this evaluator on EC2 using its instance profile")
    client = session.client("s3")
    input_hashes = {}

    def read(key):
        with io.BytesIO(client.get_object(Bucket=args.bucket, Key=key)["Body"].read()) as body:
            data = body.getvalue()
        input_hashes[key] = hashlib.sha256(data).hexdigest()
        return data

    def read_csv(key):
        return pd.read_csv(io.BytesIO(read(key)), dtype={"row_id": str, "collection_id": str})

    def write(name, data):
        key = f"{args.output_prefix}/{name}"
        body = data.encode("utf-8")
        client.put_object(Bucket=args.bucket, Key=key, Body=body, IfNoneMatch="*")
        (args.local_output / name).write_bytes(body)
        print(f"Published s3://{args.bucket}/{key}", flush=True)

    metadata = json.loads(read(f"{args.model_prefix}/model_metadata.json"))
    for name, threshold in THRESHOLDS.items():
        if metadata["models"][name]["threshold"] != threshold:
            raise ValueError(f"{name}: metadata differs from the frozen threshold")
    for name in ("train", "validation"):
        if metadata[f"{name}_key"] != f"{args.dataset_prefix}/{name}.csv":
            raise ValueError(f"{name}: model and dataset releases differ")
        if metadata[f"{name}_rows"] != EXPECTED[name][0]:
            raise ValueError(f"{name}: model metadata row count differs")

    data = {name: read_csv(f"{args.dataset_prefix}/{name}.csv") for name in EXPECTED}
    audit = read_csv(f"{args.dataset_prefix}/audit.csv")
    manifest = json.loads(read(f"{args.dataset_prefix}/dataset_manifest.json"))
    counts = validate(data, audit, manifest)
    log = read(f"{args.model_prefix}/ml-training-expanded.log").decode()
    read(f"{args.model_prefix}/requirements-ml-ec2-lock.txt")
    test = data["test"]
    x, y = test[FEATURES], test[TARGET]
    trace = audit.set_index("row_id").loc[test["row_id"]]
    seconds = ((trace["outcome_at_us"] - trace["scheduled_at_us"]) / 1e6).to_numpy()
    predicted = test[["row_id", TARGET]].copy()
    comparison = []
    for name, label in (("baseline", "Logistic Regression"), ("proposed", "XGBoost")):
        record = metadata["models"][name]
        training_seconds = record["training_time_seconds"]
        training_line = next(
            (line for line in log.splitlines() if line.strip().startswith(name + " ")), ""
        )
        if str(training_seconds) not in training_line:
            raise ValueError(f"{name}: training duration was not corroborated by the log")
        model = joblib.load(io.BytesIO(read(f"{args.model_prefix}/{name}.joblib")))
        if list(model.classes_) != [0, 1]:
            raise ValueError(f"{name}: unexpected classifier class order")
        expected_type = {"baseline": "LogisticRegression", "proposed": "XGBClassifier"}[name]
        if type(model.steps[-1][1]).__name__ != expected_type:
            raise ValueError(f"{name}: unexpected fitted estimator type")
        scores = model.predict_proba(x)[:, 1]
        if not np.isfinite(scores).all() or not np.logical_and(scores >= 0, scores <= 1).all():
            raise ValueError(f"{name}: invalid probabilities")
        elapsed = []
        for _ in range(20):
            start = perf_counter()
            model.predict_proba(x)
            elapsed.append((perf_counter() - start) * 1000)
        alerts = scores >= record["threshold"]
        tn, fp, fn, tp = map(int, confusion_matrix(y, alerts, labels=[0, 1]).ravel())
        precision, recall, _ = precision_recall_curve(y, scores)
        lead = seconds[alerts & y.eq(1).to_numpy()]
        comparison.append({
            "model": label, "threshold": record["threshold"],
            "accuracy": accuracy_score(y, alerts),
            "precision": precision_score(y, alerts, zero_division=0),
            "recall": recall_score(y, alerts),
            "f1": f1_score(y, alerts, zero_division=0),
            "roc_auc": roc_auc_score(y, scores),
            "pr_auc_trapezoid": auc(recall, precision),
            "average_precision": average_precision_score(y, scores),
            "false_positive_rate": fp / (fp + tn),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "training_seconds": training_seconds,
            "inference_batch_median_ms": float(np.median(elapsed)),
            "inference_batch_p95_ms": float(np.percentile(elapsed, 95)),
            "median_warning_seconds": float(np.median(lead)) if tp else None,
        })
        predicted[name + "_score"] = scores
        predicted[name + "_alert"] = alerts.astype(int)
        predicted[name + "_lead_seconds"] = np.where(alerts & y.eq(1).to_numpy(), seconds, np.nan)

    args.local_output.mkdir(parents=True, exist_ok=True)
    results = {
        "counts": counts, "input_sha256": input_hashes, "host": platform.node(),
        "python": platform.python_version(), "models": comparison,
        "timing": {"batch_rows": len(test), "warmup_batches": 1, "timed_batches": 20},
    }
    write("model_comparison.csv", pd.DataFrame(comparison).to_csv(index=False))
    write("test_predictions.csv", predicted.to_csv(index=False))
    write("metrics.json", json.dumps(results, indent=2, allow_nan=False))
    print(json.dumps(results, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
