"""Isolated tests. Synthetic model objects exist only in this module."""
import hashlib
import json
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from app.inference import Inference, PREFIX, verified_bytes
from app.main import app

FEATURES = {"requested_cpu": 0.04, "requested_ram": 0.01, "priority": 105, "scheduling_class": 1}


@pytest.fixture
def client():
    baseline, proposed = Mock(), Mock()
    baseline.predict_proba.return_value = [[0.25, 0.75]]
    proposed.predict_proba.return_value = [[0.75, 0.25]]
    inference = Inference({"baseline": baseline, "proposed": proposed},
                          {"baseline": 0.8, "proposed": 0.2})
    with patch.object(Inference, "load", return_value=inference):
        with TestClient(app) as test_client:
            yield test_client


def test_prediction(client):
    response = client.post("/predict", json=FEATURES)
    assert response.status_code == 200
    result = response.json()
    assert type(result["prediction"]) is int
    assert result["prediction"] == 1
    assert result["failure_probability"] == 0.25
    assert result["risk_level"] == "Low"
    assert result["models"]["baseline"]["prediction"] == 0
    assert result["models"]["proposed"]["threshold"] == 0.2


def test_health_and_dashboard(client):
    assert client.get("/live").status_code == 200
    assert client.get("/health").status_code == 200
    assert "717" in client.get("/").text
    assert client.get("/figures/roc.png").status_code == 200
    assert client.get("/static/dashboard.js").status_code == 200


@pytest.mark.parametrize("changes", [
    {"requested_cpu": "invalid"}, {"requested_ram": -1}, {"scheduling_class": 4},
    {"scheduling_class": True}, {"priority": 1.5}, {"priority": True},
    {"requested_cpu": None}, {"unknown": 0}, {"requested_cpu": True},
])
def test_invalid_input(client, changes):
    assert client.post("/predict", json={**FEATURES, **changes}).status_code == 422


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite(client, value):
    body = json.dumps(FEATURES).replace("0.04", value)
    assert client.post("/predict", content=body, headers={"Content-Type": "application/json"}).status_code == 422


def test_missing_field(client):
    assert client.post("/predict", json={}).status_code == 422


def test_missing_artifacts(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CS489_ARTIFACT_DIR", str(tmp_path))
    with TestClient(app) as client:
        assert client.get("/live").status_code == 200
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=FEATURES).status_code == 503
        assert client.post("/explain", json=FEATURES).status_code == 503
        assert client.get("/").status_code == 200
        assert "FileNotFoundError" in caplog.text


def test_corrupt_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("CS489_ARTIFACT_DIR", str(tmp_path))
    (tmp_path / "model_metadata.json").write_bytes(b"corrupt")
    with patch("joblib.load") as deserialize, TestClient(app) as client:
        assert client.get("/health").status_code == 503
        deserialize.assert_not_called()


def test_byte_verification():
    blobs = {"baseline.joblib": b"test-only data", "proposed.joblib": b"other data"}
    hashes = {f"{PREFIX}/{key}": hashlib.sha256(value).hexdigest() for key, value in blobs.items()}
    assert verified_bytes(blobs.__getitem__, hashes, PREFIX, blobs) == blobs
    blobs["proposed.joblib"] = b"changed"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verified_bytes(blobs.__getitem__, hashes, PREFIX, blobs)


def test_optional_explanation(client):
    with patch("src.ml.explain.explain_job", return_value=[{"feature": "numeric__priority", "contribution": 0.3}]) as explain:
        assert client.post("/predict", json=FEATURES).status_code == 200
        explain.assert_not_called()
        result = client.post("/explain", json=FEATURES)
        assert result.status_code == 200
        assert result.json()["contributions"][0]["contribution"] == 0.3
        explain.assert_called_once()


def test_s3_loader_verifies_release_and_reads_thresholds(tmp_path, monkeypatch):
    from io import BytesIO
    from app import inference as module

    metadata = {
        "numeric_features": list(FEATURES)[:3],
        "categorical_features": ["scheduling_class"],
        "models": {"baseline": {"threshold": 0.81}, "proposed": {"threshold": 0.21}},
    }
    blobs = {"model_metadata.json": json.dumps(metadata).encode(),
             "baseline.joblib": b"baseline fixture", "proposed.joblib": b"proposed fixture"}
    hashes = {f"{PREFIX}/{name}": hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
    (tmp_path / "results").mkdir()
    (tmp_path / "results/metrics.json").write_text(json.dumps({"input_sha256": hashes}))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.delenv("CS489_ARTIFACT_DIR", raising=False)
    monkeypatch.setenv("CS489_MODEL_PREFIX", PREFIX)
    monkeypatch.setenv("CS489_S3_BUCKET", "test-bucket")

    def model(class_name):
        pipeline = Mock()
        pipeline.classes_ = [0, 1]
        pipeline.feature_names_in_ = list(FEATURES)
        pipeline.named_steps = {"classifier": type(class_name, (), {})()}
        pipeline.predict_proba.return_value = [[0.5, 0.5]]
        return pipeline

    s3 = Mock()
    s3.get_object.side_effect = lambda **kwargs: {"Body": BytesIO(blobs[kwargs["Key"].split("/")[-1]])}
    with patch("boto3.client", return_value=s3), patch("joblib.load", side_effect=[
        model("LogisticRegression"), model("XGBClassifier")
    ]) as deserialize:
        loaded = Inference.load()
        assert loaded.thresholds == {"baseline": 0.81, "proposed": 0.21}
        assert loaded.predict(FEATURES)["prediction"] == 1
        assert deserialize.call_count == 2
        assert s3.get_object.call_count == 3

    blobs["proposed.joblib"] = b"corrupted fixture"
    with patch("boto3.client", return_value=s3), patch("joblib.load") as deserialize:
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            Inference.load()
        deserialize.assert_not_called()


def test_fitted_synthetic_pipelines_end_to_end(tmp_path, monkeypatch):
    """Exercise real preprocessing, serialization, inference and SHAP on test-only data."""
    import joblib
    import pandas as pd

    from app import inference as module
    from src.ml.train_baseline import train_baseline
    from src.ml.train_proposed import train_proposed

    numeric = list(FEATURES)[:3]
    categorical = ["scheduling_class"]
    rows = pd.DataFrame([
        {"requested_cpu": i / 32, "requested_ram": (i + 1) / 64,
         "priority": 100 + i, "scheduling_class": i % 4}
        for i in range(32)
    ])
    labels = [int(i >= 16) for i in range(32)]
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    metadata = {"numeric_features": numeric, "categorical_features": categorical,
                "models": {"baseline": {"threshold": 0.8}, "proposed": {"threshold": 0.2}}}
    (artifacts / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    for name, trainer in (("baseline", train_baseline), ("proposed", train_proposed)):
        model = trainer(rows, labels, numeric, categorical)
        joblib.dump(model, artifacts / f"{name}.joblib")
    hashes = {f"{PREFIX}/{file.name}": hashlib.sha256(file.read_bytes()).hexdigest()
              for file in artifacts.iterdir()}
    (tmp_path / "results").mkdir()
    (tmp_path / "results/metrics.json").write_text(json.dumps({"input_sha256": hashes}))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setenv("CS489_ARTIFACT_DIR", str(artifacts))
    monkeypatch.setenv("CS489_MODEL_PREFIX", PREFIX)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        result = client.post("/predict", json=FEATURES)
        assert result.status_code == 200
        output = result.json()
        for name, prediction in output["models"].items():
            pipeline = app.state.inference.models[name]
            expected = float(pipeline.predict_proba(pd.DataFrame([FEATURES]))[0][1])
            assert prediction["failure_probability"] == expected
            assert prediction["prediction"] == int(expected >= prediction["threshold"])
        explanation = client.post("/explain", json=FEATURES)
        assert explanation.status_code == 200
        assert explanation.json()["unit"] == "log-odds"
        assert 1 <= len(explanation.json()["contributions"]) <= 5


def test_malformed_json(client):
    assert client.post("/predict", content="{", headers={"Content-Type": "application/json"}).status_code == 422
