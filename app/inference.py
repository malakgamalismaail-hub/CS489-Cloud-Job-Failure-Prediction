"""Load the frozen release and serve the existing ML interfaces."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "artifacts/ml/ec2-expanded-48h-20261218T234124Z"
FEATURES = ("requested_cpu", "requested_ram", "priority", "scheduling_class")
FILES = ("model_metadata.json", "baseline.joblib", "proposed.joblib")


def verified_bytes(read, hashes, prefix, names):
    """Verify every artifact before returning any bytes to a deserializer."""
    blobs = {}
    for name in names:
        data = read(name)
        if hashlib.sha256(data).hexdigest() != hashes[f"{prefix}/{name}"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
        blobs[name] = data
    return blobs


class Inference:
    def __init__(self, models, thresholds):
        self.models = models
        self.thresholds = thresholds
        self.explanation_lock = Lock()

    @classmethod
    def load(cls):
        local = os.getenv("CS489_ARTIFACT_DIR")
        prefix = os.getenv("CS489_MODEL_PREFIX", PREFIX).strip("/")
        hashes = json.loads((ROOT / "results/metrics.json").read_text())["input_sha256"]
        if local:
            def read(name):
                return (Path(local) / name).read_bytes()
        else:
            import boto3
            from botocore.config import Config
            client = boto3.client("s3", region_name=os.getenv("AWS_REGION", "eu-north-1"),
                                  config=Config(connect_timeout=5, read_timeout=15,
                                                retries={"total_max_attempts": 2}))
            bucket = os.getenv("CS489_S3_BUCKET", "cs489project")

            def read(name):
                with client.get_object(Bucket=bucket, Key=f"{prefix}/{name}")["Body"] as body:
                    return body.read()

        blobs = verified_bytes(read, hashes, prefix, FILES)
        import joblib
        metadata = json.loads(blobs["model_metadata.json"])
        if set(metadata["numeric_features"] + metadata["categorical_features"]) != set(FEATURES):
            raise ValueError("Unexpected model features")
        models, thresholds = {}, {}
        for name, estimator in (("baseline", "LogisticRegression"), ("proposed", "XGBClassifier")):
            threshold = float(metadata["models"][name]["threshold"])
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Invalid frozen threshold")
            model = joblib.load(io.BytesIO(blobs[f"{name}.joblib"]))
            if (list(model.classes_) != [0, 1]
                    or type(model.named_steps["classifier"]).__name__ != estimator
                    or set(model.feature_names_in_) != set(FEATURES)):
                raise ValueError(f"Unexpected fitted pipeline: {name}")
            models[name], thresholds[name] = model, threshold
        service = cls(models, thresholds)
        service.predict(dict(zip(FEATURES, (0.04132080078125, 0.0102081298828125, 105, 1))))
        # Ensure explanation dependencies import before reporting readiness.
        from src.ml.explain import explain_job
        return service

    def predict(self, features):
        from src.ml.predict import predict_job
        results = {}
        for name, model in self.models.items():
            threshold = self.thresholds[name]
            output = predict_job(model, features, threshold)
            if not 0 <= output["failure_probability"] <= 1:
                raise ValueError("Invalid model probability")
            results[name] = {**output, "threshold": threshold}
        return {**results["proposed"], "models": results, "horizon_minutes": 60}

    def explain(self, features):
        from src.ml.explain import explain_job
        with self.explanation_lock:
            contributions = explain_job(self.models["proposed"], features)
        if any(not math.isfinite(item["contribution"]) for item in contributions):
            raise ValueError("Invalid SHAP contribution")
        return contributions
