# Insurance Risk Assessment Using AI

A simple base project that classifies insurance applicants as **Low / Medium / High** risk
using a Random Forest model, with a Flask web interface and JSON API.

## Structure
```
generate_data.py   -> creates synthetic dataset (data/insurance_data.csv)
train_model.py     -> trains model, prints metrics, saves models/risk_model.joblib
predict.py         -> assess() function + CLI demo
app.py             -> Flask web app + /api/assess endpoint
templates/index.html
```

## Setup & Run
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python generate_data.py         # 1. create data
python train_model.py           # 2. train model
python predict.py               # 3. (optional) CLI test
python app.py                   # 4. open http://127.0.0.1:5000
```

## API example
```bash
curl -X POST http://127.0.0.1:5000/api/assess -H "Content-Type: application/json" \
 -d '{"age":45,"bmi":31,"smoker":1,"annual_income":50000,"driving_violations":2,"previous_claims":1,"chronic_conditions":1,"vehicle_age":8}'
```

## Extending
- Replace the synthetic CSV with real data (keep the same columns, or edit `FEATURES` in train_model.py).
- Try Gradient Boosting / XGBoost, add SHAP explanations, or store assessments in a database.

> Educational demo only — not for real underwriting decisions.
