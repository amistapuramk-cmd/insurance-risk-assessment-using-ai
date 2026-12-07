"""Prediction helper used by the web app and CLI."""
import joblib
import pandas as pd

_bundle = None

def _load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load("models/risk_model.joblib")
    return _bundle

PREMIUM_MULTIPLIER = {"Low": 1.0, "Medium": 1.5, "High": 2.3}

def assess(customer: dict) -> dict:
    b = _load()
    X = pd.DataFrame([customer])[b["features"]]
    model = b["model"]
    label = model.predict(X)[0]
    probs = dict(zip(model.classes_, model.predict_proba(X)[0].round(3).tolist()))
    return {"risk_level": label, "probabilities": probs,
            "premium_multiplier": PREMIUM_MULTIPLIER[label]}

if __name__ == "__main__":
    sample = dict(age=45, bmi=31.0, smoker=1, annual_income=50000,
                  driving_violations=2, previous_claims=1,
                  chronic_conditions=1, vehicle_age=8)
    print(assess(sample))
