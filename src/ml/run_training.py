import argparse
import time
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from .s3_io import read_csv, save_model, save_json
from .train_baseline import train_baseline
from .train_proposed import train_proposed
from .explain import explain_validation


def evaluate_model(model, X, y):

    probabilities = model.predict_proba(X)[:, 1]

    thresholds = np.linspace(0.05, 0.95, 19)

    best_threshold = max(
        thresholds,
        key=lambda t: f1_score(
            y,
            probabilities >= t,
            zero_division=0
        )
    )

    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    return {
        "threshold": float(best_threshold),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y, probabilities)
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bucket", default="cs489project"
    )

    parser.add_argument(
        "--train-key", required=True
    )

    parser.add_argument(
        "--validation-key", required=True
    )

    parser.add_argument(
        "--target", required=True
    )

    parser.add_argument(
        "--numeric", nargs="*", default=[]
    )

    parser.add_argument(
        "--categorical", nargs="*", default=[]
    )

    parser.add_argument(
        "--artifact-prefix", default="artifacts/ml"
    )

    args = parser.parse_args()

    features = args.numeric + args.categorical

    if not features or args.target in features:
        raise ValueError("Invalid feature configuration")

    if len(features) != len(set(features)):
        raise ValueError("Duplicate input features")

    if args.train_key == args.validation_key:
        raise ValueError(
            "Training and validation must be separate datasets"
        )

    print("Reading datasets from AWS S3")

    train = read_csv(
        args.bucket, args.train_key
    )

    validation = read_csv(
        args.bucket, args.validation_key
    )

    X_train = train[features]
    y_train = train[args.target]

    X_val = validation[features]
    y_val = validation[args.target]

    for labels in [y_train, y_val]:

        if not labels.isin([0, 1]).all():
            raise ValueError(
                "Target must contain binary labels"
            )

        if labels.nunique() != 2:
            raise ValueError(
                "Both classes must be present"
            )

    metadata = {
        "numeric_features": args.numeric,
        "categorical_features": args.categorical,
        "target": args.target,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_key": args.train_key,
        "validation_key": args.validation_key,
        "models": {}
    }

    trainers = {
        "baseline": train_baseline,
        "proposed": train_proposed
    }

    for name, trainer in trainers.items():

        print(f"Training {name}")

        start = time.perf_counter()

        model = trainer(
            X_train,
            y_train,
            args.numeric,
            args.categorical
        )

        training_time = time.perf_counter() - start

        metrics = evaluate_model(
            model,
            X_val,
            y_val
        )

        metrics["training_time_seconds"] = training_time

        metadata["models"][name] = metrics

        save_model(
            model,
            args.bucket,
            f"{args.artifact_prefix}/{name}.joblib"
        )

        if name == "proposed":

            print("Generating SHAP explanations")

            explain_validation(
                model,
                X_val,
                args.bucket,
                args.artifact_prefix
            )

        print(name, metrics)

    save_json(
        metadata,
        args.bucket,
        f"{args.artifact_prefix}/model_metadata.json"
    )

    print("Training completed successfully")


if __name__ == "__main__":
    main()