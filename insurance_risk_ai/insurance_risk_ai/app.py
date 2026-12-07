"""Flask web app: fill in customer details, get an AI risk assessment."""
from flask import Flask, render_template, request, jsonify
from predict import assess

app = Flask(__name__)
FIELDS = ["age", "bmi", "smoker", "annual_income", "driving_violations",
          "previous_claims", "chronic_conditions", "vehicle_age"]

@app.route("/", methods=["GET", "POST"])
def index():
    result, error, values = None, None, {}
    if request.method == "POST":
        try:
            values = {f: float(request.form[f]) for f in FIELDS}
            result = assess(values)
        except (KeyError, ValueError):
            error = "Please fill in all fields with valid numbers."
    return render_template("index.html", result=result, error=error, values=values)

@app.route("/api/assess", methods=["POST"])
def api():
    try:
        data = request.get_json(force=True)
        return jsonify(assess({f: float(data[f]) for f in FIELDS}))
    except (KeyError, ValueError, TypeError):
        return jsonify({"error": f"Provide numeric fields: {FIELDS}"}), 400

if __name__ == "__main__":
    app.run(debug=True)
