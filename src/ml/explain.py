import io
import shap
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .s3_io import get_s3_client, save_json


def calculate_shap(model, data):

    preprocessor = model.named_steps["preprocessing"]
    classifier = model.named_steps["classifier"]

    transformed = preprocessor.transform(data)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)

    values = np.asarray(explainer.shap_values(transformed))

    return values, feature_names


def explain_job(model, features):

    data = pd.DataFrame([features])

    values, names = calculate_shap(model, data)

    contributions = [
        {
            "feature": str(name),
            "contribution": float(value)
        }
        for name, value in zip(names, values[0])
    ]

    return sorted(
        contributions,
        key=lambda x: abs(x["contribution"]),
        reverse=True
    )[:5]


def explain_validation(model, X_val, bucket, prefix):

    sample = X_val.sample(
        n=min(200, len(X_val)),
        random_state=42
    )

    values, names = calculate_shap(model, sample)

    importance = np.abs(values).mean(axis=0)

    results = pd.DataFrame({
        "feature": names,
        "importance": importance
    }).sort_values("importance", ascending=False)

    top = results.head(15)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(top["feature"], top["importance"])
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title("XGBoost Feature Importance")

    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    buffer.seek(0)

    get_s3_client().upload_fileobj(
        buffer,
        bucket,
        f"{prefix}/shap_importance.png",
        ExtraArgs={"ContentType": "image/png"}
    )

    save_json(
        results.to_dict(orient="records"),
        bucket,
        f"{prefix}/shap_importance.json"
    )