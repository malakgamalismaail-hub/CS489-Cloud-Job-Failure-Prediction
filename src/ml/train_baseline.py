from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from .preprocessing import build_preprocessor


def train_baseline(X_train, y_train, numeric_features, categorical_features):

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    return model