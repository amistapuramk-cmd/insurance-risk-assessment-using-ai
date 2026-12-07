"""Generate a synthetic insurance customer dataset with a risk label.
Replace data/insurance_data.csv with real data when available."""
import numpy as np
import pandas as pd

def generate(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 80, n),
        "bmi": np.round(rng.normal(27, 5, n).clip(15, 50), 1),
        "smoker": rng.choice([0, 1], n, p=[0.8, 0.2]),
        "annual_income": rng.integers(15000, 200000, n),
        "driving_violations": rng.poisson(0.5, n),
        "previous_claims": rng.poisson(0.8, n),
        "chronic_conditions": rng.choice([0, 1, 2, 3], n, p=[0.6, 0.25, 0.1, 0.05]),
        "vehicle_age": rng.integers(0, 20, n),
    })
    score = (
        0.03 * (df.age - 18)
        + 0.08 * (df.bmi - 25).clip(lower=0)
        + 2.0 * df.smoker
        + 0.9 * df.driving_violations
        + 0.8 * df.previous_claims
        + 1.0 * df.chronic_conditions
        + 0.05 * df.vehicle_age
        - df.annual_income / 100000
        + rng.normal(0, 0.8, n)
    )
    df["risk_level"] = pd.cut(score, bins=[-np.inf, 2.5, 4.5, np.inf],
                              labels=["Low", "Medium", "High"])
    return df

if __name__ == "__main__":
    df = generate()
    df.to_csv("data/insurance_data.csv", index=False)
    print("Saved data/insurance_data.csv", df.shape)
    print(df.risk_level.value_counts())
