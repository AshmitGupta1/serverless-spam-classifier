import os
import re
import time
import joblib
from flask import Flask, request, jsonify, send_file

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "spam_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

URGENT_WORDS = {
    "urgent", "immediately", "action required", "within", "hours", "now",
    "expire", "expires", "suspended", "suspension", "locked", "final notice",
    "act now", "limited time", "hurry", "asap", "deadline"
}
FINANCIAL_WORDS = {
    "bank", "account", "card", "credit", "debit", "payment", "wire", "transfer",
    "refund", "tax", "invoice", "loan", "cash", "money", "dollar", "usd", "$",
    "£", "₹", "prize", "won", "win", "winner", "gift", "free", "claim", "lottery"
}
IMPERSONATION_WORDS = {
    "verify", "identity", "security", "support", "admin", "service", "official",
    "confirm", "update", "login", "sign in", "password", "pin", "otp", "kyc",
    "netflix", "amazon", "paypal", "apple", "microsoft", "irs", "fedex", "usps"
}
URL_REGEX = re.compile(r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(com|net|org|xyz|top|info|co|in|ly|me|link)/\S*)", re.IGNORECASE)


def analyze_signals(text: str):
    lower = text.lower()
    triggers = []

    urgent_hits = sum(1 for w in URGENT_WORDS if w in lower)
    financial_hits = sum(1 for w in FINANCIAL_WORDS if w in lower)
    impersonation_hits = sum(1 for w in IMPERSONATION_WORDS if w in lower)
    has_url = bool(URL_REGEX.search(text))
    has_pin_otp = any(w in lower for w in ("pin", "otp", "password", "passcode", "cvv"))

    if urgent_hits > 0:
        triggers.append({"label": "Urgent Action", "icon": "⏳", "tone": "red"})
    if has_url:
        triggers.append({"label": "Suspicious URL", "icon": "🔗", "tone": "blue"})
    if financial_hits > 0:
        triggers.append({"label": "Financial / Prize", "icon": "💰", "tone": "amber"})
    if impersonation_hits > 0:
        triggers.append({"label": "Impersonation", "icon": "🏛️", "tone": "purple"})
    if has_pin_otp:
        triggers.append({"label": "Credential / PIN", "icon": "🔐", "tone": "pink"})

    # Urgency level
    if urgent_hits >= 2 or ("urgent" in lower and ("!" in text or has_url)):
        urgency_level = "High"
    elif urgent_hits == 1 or text.count("!") >= 2:
        urgency_level = "Moderate"
    else:
        urgency_level = "Low"

    # All-caps word ratio
    alpha_words = [w for w in re.findall(r"[A-Za-z]{2,}", text)]
    caps_words = [w for w in alpha_words if w.isupper()]
    caps_ratio = (len(caps_words) / len(alpha_words)) if alpha_words else 0.0
    if caps_ratio >= 0.35 or len(caps_words) >= 4:
        caps_level = "High"
    elif caps_ratio >= 0.1 or len(caps_words) >= 1:
        caps_level = "Moderate"
    else:
        caps_level = "Low"

    return {
        "triggers": triggers,
        "urgency": urgency_level,
        "links": "Present" if has_url else "None",
        "all_caps": caps_level,
    }


@app.route("/")
def home():
    return send_file(os.path.join(BASE_DIR, "index.html"))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "online"})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        start = time.perf_counter()
        data = request.get_json(silent=True) or {}
        text = data.get("text", "")

        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Please enter a message to analyze."}), 400

        data_vec = vectorizer.transform([text])

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(data_vec)[0]
            classes = list(model.classes_)
            spam_idx = classes.index(0) if 0 in classes else 0
            ham_idx = classes.index(1) if 1 in classes else (1 - spam_idx)
            spam_prob = round(float(probs[spam_idx]) * 100, 1)
            ham_prob = round(float(probs[ham_idx]) * 100, 1)
        else:
            pred = int(model.predict(data_vec)[0])
            spam_prob = 100.0 if pred == 0 else 0.0
            ham_prob = 100.0 - spam_prob

        if spam_prob >= 50.0:
            classification = "SPAM"
            risk_level = "high"
        elif spam_prob >= 25.0:
            classification = "SUSPICIOUS"
            risk_level = "medium"
        else:
            classification = "HAM"
            risk_level = "low"

        signals = analyze_signals(text)
        latency_ms = max(1, round((time.perf_counter() - start) * 1000))

        # Build human-readable summary
        trigger_names = [t["label"].lower() for t in signals["triggers"]]
        if classification == "SPAM":
            detail = (
                f"This message exhibits {', '.join(trigger_names[:3])} patterns commonly seen in spam and phishing scams."
                if trigger_names
                else "The TF-IDF + Logistic Regression model detected strong statistical patterns associated with spam."
            )
            alert_title = "High Risk Alert"
        elif classification == "SUSPICIOUS":
            detail = (
                f"Borderline risk score with signals including {', '.join(trigger_names[:3])}. Verify the sender before taking action."
                if trigger_names
                else "This message contains borderline spam phrasing. Double-check the sender before clicking links or replying."
            )
            alert_title = "Moderate Caution"
        else:
            detail = "No strong spam or phishing patterns detected. The phrasing aligns closely with normal conversation."
            alert_title = "Looks Safe"

        return jsonify({
            "status": "success",
            "classification": classification,
            "risk_level": risk_level,
            "spam_prob": spam_prob,
            "ham_prob": ham_prob,
            "latency_ms": latency_ms,
            "alert_title": alert_title,
            "explanation": detail,
            "triggers": signals["triggers"],
            "metrics": {
                "urgency": signals["urgency"],
                "links": signals["links"],
                "all_caps": signals["all_caps"],
            },
            "input_text": text,
        })
    except Exception as e:
        return jsonify({"error": f"Inference error: {str(e)}"}), 500