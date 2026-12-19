import numpy as np
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from .preprocessing import build_preprocessor


def train_proposed(X_train, y_train, numeric_features, categorical_features):

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    labels = np.asarray(y_train)
    positives = np.sum(labels == 1)
    negatives = np.sum(labels == 0)

    if positives == 0 or negatives == 0:
        raise ValueError("Training data must contain both classes")

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=negatives / positives,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=2
        ))
    ])

    model.fit(X_train, y_train)

    return model