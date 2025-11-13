from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import shap

app = Flask(__name__)
CORS(app)

# Load model and dataset
model = joblib.load("heart_rf_model.joblib")
df = pd.read_csv("heart.csv")

FEATURES = ['age','sex','cp','trestbps','chol','fbs','restecg',
            'thalach','exang','oldpeak','slope','ca','thal']

background = df[FEATURES].sample(n=min(100, len(df)), random_state=42)
explainer = shap.Explainer(model, background)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    x = [float(data.get(f, 0)) for f in FEATURES]
    arr = np.array(x).reshape(1, -1)

    pred = int(model.predict(arr)[0])
    prob = float(model.predict_proba(arr)[0,1])

    shap_vals = explainer(arr)
    sv = shap_vals.values

    if sv.ndim == 3:
        contributions = sv[0, :, 1]
    else:
        contributions = sv[0, :]

    shap_list = []
    for fname, val, contrib in zip(FEATURES, x, contributions):
        shap_list.append({
            "feature": fname,
            "value": val,
            "contribution": float(contrib)
        })

    shap_list = sorted(shap_list, key=lambda x: abs(x["contribution"]), reverse=True)[:3]

    return jsonify({
        "prediction": pred,
        "probability": prob,
        "shap": shap_list
    })

if __name__ == "__main__":
    app.run(debug=True)
