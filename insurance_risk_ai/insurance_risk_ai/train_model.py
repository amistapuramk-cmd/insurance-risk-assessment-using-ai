"""Train and save the risk classification model."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

FEATURES = ["age", "bmi", "smoker", "annual_income", "driving_violations",
            "previous_claims", "chronic_conditions", "vehicle_age"]

def main():
    df = pd.read_csv("data/insurance_data.csv")
    X, y = df[FEATURES], df["risk_level"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=42)
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    print("Accuracy:", round(accuracy_score(y_te, pred), 3))
    print(classification_report(y_te, pred))

    imp = sorted(zip(FEATURES, model.feature_importances_), key=lambda t: -t[1])
    print("Feature importance:")
    for f, v in imp:
        print(f"  {f:20s} {v:.3f}")

    joblib.dump({"model": model, "features": FEATURES}, "models/risk_model.joblib")
    print("Model saved to models/risk_model.joblib")

if __name__ == "__main__":
    main()
