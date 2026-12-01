import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from train_domain_models import create_preprocessor, get_models

THRESHOLD = 0.40

print("\n========== FINAL CANDIDATE MODEL ==========")

# Load original complete training split and held-out test split.
X_train = pd.read_csv(
    "data/processed/phiusiil_domain_url_X_train.csv"
)
y_train = pd.read_csv(
    "data/processed/phiusiil_domain_train_y.csv"
).iloc[:, 0]

X_test = pd.read_csv(
    "data/processed/phiusiil_domain_url_X_test.csv"
)
y_test = pd.read_csv(
    "data/processed/phiusiil_domain_test_y.csv"
).iloc[:, 0]

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and test feature columns differ!")

if len(X_train) != len(y_train) or len(X_test) != len(y_test):
    raise ValueError("Feature and label counts do not match!")

# Train using the complete original training split.
pipeline = Pipeline([
    ("preprocessor", create_preprocessor(X_train)),
    ("classifier", get_models()["LogisticRegression"])
])

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print("Selected threshold:", THRESHOLD)

pipeline.fit(X_train, y_train)

# Evaluate the candidate using the selected threshold.
probabilities = pipeline.predict_proba(X_test)
phishing_index = list(pipeline.classes_).index(1)
phishing_prob = probabilities[:, phishing_index]

predictions = (phishing_prob >= THRESHOLD).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

print("\n========== FINAL TEST RESULTS ==========")
print("Threshold :", THRESHOLD)
print("Accuracy  :", round(accuracy_score(y_test, predictions), 6))
print("Precision :", round(
    precision_score(y_test, predictions, zero_division=0), 6
))
print("Recall    :", round(recall_score(y_test, predictions), 6))
print("F1-score  :", round(f1_score(y_test, predictions), 6))
print("ROC-AUC   :", round(roc_auc_score(y_test, phishing_prob), 6))
print("PR-AUC    :", round(
    average_precision_score(y_test, phishing_prob), 6
))

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Legitimate", "Phishing"],
    zero_division=0
))

# Save as a separate candidate. Do not overwrite production.
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

model_path = "models/phishguard_url_logistic_regression_threshold_040.joblib"

joblib.dump({
    "pipeline": pipeline,
    "threshold": THRESHOLD
}, model_path)

report = pd.DataFrame([{
    "Threshold": THRESHOLD,
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions, zero_division=0),
    "Recall": recall_score(y_test, predictions),
    "F1_Score": f1_score(y_test, predictions),
    "ROC_AUC": roc_auc_score(y_test, phishing_prob),
    "PR_AUC": average_precision_score(y_test, phishing_prob),
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp
}])

report.to_csv(
    "reports/phiusiil_final_threshold_040_test_results.csv",
    index=False
)

print("\nCandidate saved:", model_path)
print("Report saved: reports/phiusiil_final_threshold_040_test_results.csv")
print("Existing production model was NOT modified.")

print("\n========== COMPLETED ==========")
