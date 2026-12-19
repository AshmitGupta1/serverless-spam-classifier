import os
import joblib
from flask import Flask, request, jsonify, send_file

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "spam_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

 
@app.route("/")
def home():
    return send_file(os.path.join(BASE_DIR, "index.html"))


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please enter a message first."}), 400

    data_vec = vectorizer.transform([text])
    prediction = int(model.predict(data_vec)[0])
    result_label = "HAM" if prediction == 1 else "SPAM"

    confidence = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(data_vec)[0]
        pred_idx = list(model.classes_).index(prediction)
        confidence = round(float(probs[pred_idx]) * 100, 1)

    return jsonify({
        "status": "success",
        "classification": result_label,
        "confidence": confidence,
        "input_text": text
    })