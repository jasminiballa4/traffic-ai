from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

app = Flask(__name__)

# =========================
# Load Model (safe path)
# =========================
model_path = os.path.join(os.path.dirname(__file__), "../Model/traffic_model.pkl")
model = joblib.load(model_path)


# =========================
# Home Route (UI)
# =========================
@app.route("/")
def home():
    return render_template("index.html")


# =========================
# Form Prediction Route (UI)
# =========================
@app.route("/predict-form", methods=["POST"])
def predict_form():
    day = int(request.form["day"])
    hour = int(request.form["hour"])
    vehicles = int(request.form["vehicles"])

    input_data = pd.DataFrame({
        "day": [day],
        "hour": [hour],
        "vehicles_per_min": [vehicles]
    })

    prediction = model.predict(input_data)

    return render_template("index.html", result=round(prediction[0], 2))


# =========================
# API Route (JSON)
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    input_data = pd.DataFrame({
        "day": [data["day"]],
        "hour": [data["hour"]],
        "vehicles_per_min": [data["vehicles_per_min"]]
    })

    prediction = model.predict(input_data)

    return jsonify({
        "recommended_green_time": round(prediction[0], 2)
    })


# =========================
# Run App (IMPORTANT)
# =========================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)