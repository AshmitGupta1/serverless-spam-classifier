import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

# 1. Load, clean, and deduplicate dataset
df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]
df["label"] = df["label"].astype(str).str.strip().str.lower()
df["text"] = df["text"].astype(str).str.strip()
df["label_num"] = df["label"].map({"ham": 1, "spam": 0})

df = df.dropna(subset=["label_num", "text"])
before_dedup = len(df)
df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
df["label_num"] = df["label_num"].astype(int)

print(f"Rows loaded: {before_dedup} -> Unique rows after deduplication: {len(df)}")
print(f"Class counts (0=SPAM, 1=HAM): {df['label_num'].value_counts().sort_index().to_dict()}")

# 2. Stratified split (preserves spam/ham ratio)
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label_num"],
    test_size=0.2,
    random_state=42,
    stratify=df["label_num"],
)


def print_metrics(title, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred, pos_label=0) * 100
    rec = recall_score(y_true, y_pred, pos_label=0) * 100
    f1 = f1_score(y_true, y_pred, pos_label=0) * 100
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"\n=== {title} ===")
    print(f"Accuracy      : {acc:.2f}%")
    print(f"Spam Precision: {prec:.2f}%  (when it says SPAM, how often it's right)")
    print(f"Spam Recall   : {rec:.2f}%  (of all real SPAM, how much it caught)")
    print(f"Spam F1-Score : {f1:.2f}%")
    print("Confusion Matrix [rows=actual, cols=pred | 0=SPAM, 1=HAM]:")
    print(f"  Actual SPAM -> Caught: {cm[0, 0]}, Missed (as HAM): {cm[0, 1]}")
    print(f"  Actual HAM  -> False Alarm (as SPAM): {cm[1, 0]}, Allowed: {cm[1, 1]}")


# 3. Baseline model (original guide setup) for comparison
base_vec = TfidfVectorizer(min_df=1, stop_words="english", lowercase=True)
base_clf = LogisticRegression(random_state=42)
base_clf.fit(base_vec.fit_transform(X_train), y_train)
base_preds = base_clf.predict(base_vec.transform(X_test))
print_metrics("Baseline (Original Guide)", y_test, base_preds)

# 4. Tuned Pipeline via 5-fold Stratified CV (scored on Spam F1)
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2)),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__stop_words": [None, "english"],
    "clf__C": [1.0, 2.0, 5.0],
    "clf__class_weight": [None, "balanced"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
spam_f1_scorer = make_scorer(f1_score, pos_label=0)

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring=spam_f1_scorer,
    cv=cv,
    n_jobs=1,  # Keeps Codespace CPU calm
)
grid.fit(X_train, y_train)

print(f"\nBest CV Params : {grid.best_params_}")
print(f"Best CV Spam F1: {grid.best_score_ * 100:.2f}%")

best_pipe = grid.best_estimator_
best_preds = best_pipe.predict(X_test)
print_metrics("Improved (Tuned CV Model)", y_test, best_preds)

# 5. Extract standalone artifacts so app.py works with zero changes
best_vectorizer = best_pipe.named_steps["tfidf"]
best_model = best_pipe.named_steps["clf"]

# Sanity check on real-world phrases (not used in training or test metrics)
print("\n=== Qualitative Sanity Check ===")
sample_messages = [
    "you win a iPhone please enter pin",
    "WIN a free iPhone now! Click here to claim",
    "URGENT! Your bank account is locked. Verify at http://fake-link.com",
    "Hey, are we still meeting at 4 PM at the library?",
    "Mom asked if you can pick up milk on the way home.",
]
spam_idx = list(best_model.classes_).index(0)
for msg in sample_messages:
    probs = best_model.predict_proba(best_vectorizer.transform([msg]))[0]
    spam_pct = probs[spam_idx] * 100
    label = "SPAM" if spam_pct >= 50 else "HAM"
    print(f"  [{label:4s} | {spam_pct:5.1f}% spam] {msg}")

# 6. Export artifacts
joblib.dump(best_model, "spam_model.pkl")
joblib.dump(best_vectorizer, "vectorizer.pkl")
print("\nSaved spam_model.pkl and vectorizer.pkl successfully!")
