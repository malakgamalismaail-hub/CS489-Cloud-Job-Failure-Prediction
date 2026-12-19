import pandas as pd

from .train_baseline import train_baseline
from .train_proposed import train_proposed
from .predict import predict_job

X = pd.DataFrame({
    "example_numeric": [1, 2, 3, 4, 5, 6, 7, 8],
    "example_category": ["A", "B", "A", "B", "A", "B", "A", "B"]
})

y = [0, 0, 0, 0, 1, 1, 1, 1]

numeric = ["example_numeric"]
categorical = ["example_category"]

baseline = train_baseline(X, y, numeric, categorical)
proposed = train_proposed(X, y, numeric, categorical)

job = {
    "example_numeric": 6,
    "example_category": "B"
}

print("Baseline:", predict_job(baseline, job))
print("XGBoost:", predict_job(proposed, job))

print("Pipeline test passed")