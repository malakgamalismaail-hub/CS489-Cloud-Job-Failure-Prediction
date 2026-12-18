import pandas as pd


def predict_job(model, features, threshold=0.5):

    input_data = pd.DataFrame([features])

    probability = float(model.predict_proba(input_data)[0][1])

    prediction = int(probability >= threshold)

    if probability < 0.3:
        risk = "Low"
    elif probability < 0.7:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "failure_probability": probability,
        "prediction": prediction,
        "risk_level": risk
    }