import os
import re
import sqlite3
import time
import joblib
from flask import Flask, request, jsonify, send_file, session
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-fallback-secret-change-in-vercel")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = bool(os.environ.get("VERCEL"))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "spam_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

# Database configuration: Neon PostgreSQL on Vercel, automatic SQLite fallback locally
RAW_DB_URL = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL")
if RAW_DB_URL and RAW_DB_URL.startswith("postgres://"):
    RAW_DB_URL = RAW_DB_URL.replace("postgres://", "postgresql://", 1)
USE_POSTGRES = bool(RAW_DB_URL)

if USE_POSTGRES:
    import psycopg2
    from psycopg2.extras import RealDictCursor

_db_initialized = False


def get_db_connection():
    if USE_POSTGRES:
        return psycopg2.connect(RAW_DB_URL, cursor_factory=RealDictCursor)
    db_path = "/tmp/spamshield.db" if os.environ.get("VERCEL") else os.path.join(BASE_DIR, "spamshield.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def run_query(query, params=(), fetchone=False, fetchall=False, commit=False):
    sql = query if USE_POSTGRES else query.replace("%s", "?")
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        result = None
        if fetchone:
            row = cur.fetchone()
            result = dict(row) if row is not None else None
        elif fetchall:
            rows = cur.fetchall()
            result = [dict(r) for r in rows]
        if commit:
            conn.commit()
        cur.close()
        return result
    finally:
        conn.close()


def ensure_db():
    global _db_initialized
    if _db_initialized:
        return
    id_col = "SERIAL PRIMARY KEY" if USE_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS users (
                id {id_col},
                name VARCHAR(100) NOT NULL,
                email VARCHAR(160) UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS scan_history (
                id {id_col},
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                message_text TEXT NOT NULL,
                classification VARCHAR(20) NOT NULL,
                spam_prob REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        cur.close()
        _db_initialized = True
    finally:
        conn.close()


# Threat signal keywords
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
URL_REGEX = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(com|net|org|xyz|top|info|co|in|ly|me|link)/\S*)",
    re.IGNORECASE,
)
EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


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

    if urgent_hits >= 2 or ("urgent" in lower and ("!" in text or has_url)):
        urgency_level = "High"
    elif urgent_hits == 1 or text.count("!") >= 2:
        urgency_level = "Moderate"
    else:
        urgency_level = "Low"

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


def format_timestamp(ts):
    if hasattr(ts, "strftime"):
        return ts.strftime("%Y-%m-%d %H:%M")
    return str(ts)[:16]


@app.route("/")
def home():
    return send_file(os.path.join(BASE_DIR, "index.html"))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "database": "postgresql" if USE_POSTGRES else "sqlite-fallback",
    })


# ---------------- AUTHENTICATION ROUTES ----------------

@app.route("/api/signup", methods=["POST"])
def signup():
    try:
        ensure_db()
        data = request.get_json(silent=True) or {}
        name = (data.get("name") or "").strip()
        email = (data.get("email") or "").strip().lower()
        password = data.get("password") or ""

        if len(name) < 2:
            return jsonify({"error": "Please enter your full name (at least 2 characters)."}), 400
        if not EMAIL_REGEX.match(email):
            return jsonify({"error": "Please enter a valid email address."}), 400
        if len(password) < 6:
            return jsonify({"error": "Password must be at least 6 characters long."}), 400

        existing = run_query("SELECT id FROM users WHERE email = %s", (email,), fetchone=True)
        if existing:
            return jsonify({"error": "An account with this email already exists. Please log in."}), 409

        pw_hash = generate_password_hash(password)
        user = run_query(
            "INSERT INTO users (name, email, password_hash) VALUES (%s, %s, %s) RETURNING id, name, email",
            (name, email, pw_hash),
            fetchone=True,
            commit=True,
        )

        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["user_email"] = user["email"]

        return jsonify({"status": "success", "user": user}), 201
    except Exception as e:
        return jsonify({"error": f"Signup failed: {str(e)}"}), 500


@app.route("/api/login", methods=["POST"])
def login():
    try:
        ensure_db()
        data = request.get_json(silent=True) or {}
        email = (data.get("email") or "").strip().lower()
        password = data.get("password") or ""

        if not email or not password:
            return jsonify({"error": "Email and password are required."}), 400

        user = run_query(
            "SELECT id, name, email, password_hash FROM users WHERE email = %s",
            (email,),
            fetchone=True,
        )
        if not user or not check_password_hash(user["password_hash"], password):
            return jsonify({"error": "Invalid email or password."}), 401

        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["user_email"] = user["email"]

        return jsonify({
            "status": "success",
            "user": {"id": user["id"], "name": user["name"], "email": user["email"]},
        })
    except Exception as e:
        return jsonify({"error": f"Login failed: {str(e)}"}), 500


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"status": "success"})


@app.route("/api/me", methods=["GET"])
def current_user():
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({"authenticated": False, "user": None})
    return jsonify({
        "authenticated": True,
        "user": {
            "id": user_id,
            "name": session.get("user_name"),
            "email": session.get("user_email"),
        },
    })


@app.route("/api/history", methods=["GET"])
def get_history():
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({"error": "Login required."}), 401
    try:
        ensure_db()
        rows = run_query(
            """
            SELECT id, message_text, classification, spam_prob, created_at
            FROM scan_history
            WHERE user_id = %s
            ORDER BY id DESC
            LIMIT 10
            """,
            (user_id,),
            fetchall=True,
        )
        history = [
            {
                "id": r["id"],
                "message_text": r["message_text"],
                "classification": r["classification"],
                "spam_prob": round(float(r["spam_prob"]), 1),
                "created_at": format_timestamp(r["created_at"]),
            }
            for r in rows
        ]
        return jsonify({"status": "success", "history": history})
    except Exception as e:
        return jsonify({"error": f"Could not load history: {str(e)}"}), 500


@app.route("/api/history", methods=["DELETE"])
def clear_history():
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({"error": "Login required."}), 401
    try:
        ensure_db()
        run_query("DELETE FROM scan_history WHERE user_id = %s", (user_id,), commit=True)
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"error": f"Could not clear history: {str(e)}"}), 500


# ---------------- PROTECTED PREDICTION ROUTE ----------------

@app.route("/predict", methods=["POST"])
def predict():
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({
            "error": "Please log in or create an account to analyze messages.",
            "auth_required": True,
        }), 401

    try:
        ensure_db()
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

        # Save scan to database
        run_query(
            """
            INSERT INTO scan_history (user_id, message_text, classification, spam_prob)
            VALUES (%s, %s, %s, %s)
            """,
            (user_id, text.strip()[:250], classification, spam_prob),
            commit=True,
        )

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