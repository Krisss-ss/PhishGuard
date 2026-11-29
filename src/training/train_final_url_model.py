import os
import sys
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from train_domain_models import (
    load_domain_data,
    create_preprocessor,
    get_models
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Load domain-level URL-only data
X_train, X_test, y_train, y_test = load_domain_data("url")

print("\nPHIUSIIL URL-ONLY DOMAIN-LEVEL EVALUATION")
print("=" * 55)

# Select Logistic Regression as the primary candidate
models = get_models()
model = models["LogisticRegression"]

pipeline = Pipeline([
    ("preprocessor", create_preprocessor(X_train)),
    ("classifier", model)
])

print("\nTraining Logistic Regression...")

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)
probabilities = pipeline.predict_proba(X_test)[:, 1]

print("\nFINAL EVALUATION")
print("-" * 55)

print("Accuracy :", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))
print("Recall   :", recall_score(y_test, predictions))
print("F1-score :", f1_score(y_test, predictions))
print("ROC-AUC  :", roc_auc_score(y_test, probabilities))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Legitimate", "Phishing"]
))

# Save final candidate model
joblib.dump(
    pipeline,
    "models/phishguard_url_logistic_regression.joblib"
)

print("\nModel saved successfully:")
print("models/phishguard_url_logistic_regression.joblib")