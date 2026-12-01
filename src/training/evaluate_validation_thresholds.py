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
    confusion_matrix
)

from train_domain_models import create_preprocessor, get_models

print("\n========== VALIDATION THRESHOLD EXPERIMENT ==========")

# Load only training and validation data.
X_train = pd.read_csv(
    "data/processed/phiusiil_domain_url_X_train_tuned.csv"
)

y_train = pd.read_csv(
    "data/processed/phiusiil_domain_train_tuned_y.csv"
).iloc[:, 0]

X_val = pd.read_csv(
    "data/processed/phiusiil_domain_url_X_validation_tuned.csv"
)

y_val = pd.read_csv(
    "data/processed/phiusiil_domain_validation_tuned_y.csv"
).iloc[:, 0]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Features:", X_train.shape[1])

if list(X_train.columns) != list(X_val.columns):
    raise ValueError("Training and validation feature columns differ!")

if len(X_train) != len(y_train) or len(X_val) != len(y_val):
    raise ValueError("Feature and label counts do not match!")

# Use the existing Logistic Regression configuration.
model = get_models()["LogisticRegression"]

pipeline = Pipeline([
    ("preprocessor", create_preprocessor(X_train)),
    ("classifier", model)
])

print("\nTraining Logistic Regression on training split...")
pipeline.fit(X_train, y_train)

# Predict validation probabilities.
probabilities = pipeline.predict_proba(X_val)

phishing_index = list(pipeline.classes_).index(1)
phishing_prob = probabilities[:, phishing_index]

print("\nValidation ROC-AUC:",
      round(roc_auc_score(y_val, phishing_prob), 6))

print("Validation PR-AUC:",
      round(average_precision_score(y_val, phishing_prob), 6))

thresholds = [0.50, 0.40, 0.30, 0.20, 0.10, 0.05, 0.01]

results = []

print("\n========== THRESHOLD COMPARISON ==========")
print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<12}"
    f"{'FP':<10}"
    f"{'FN':<10}"
)

for threshold in thresholds:

    predictions = (phishing_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(y_val, predictions)
    f1 = f1_score(y_val, predictions)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    })

    print(
        f"{threshold:<12.2f}"
        f"{accuracy:<12.4f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
        f"{fp:<10}"
        f"{fn:<10}"
    )

results_df = pd.DataFrame(results)

os.makedirs("reports", exist_ok=True)

output_path = "reports/phiusiil_validation_threshold_comparison.csv"
results_df.to_csv(output_path, index=False)

best_f1 = results_df.loc[results_df["F1_Score"].idxmax()]

print("\n========== BEST F1 ON VALIDATION ==========")
print("Threshold:", best_f1["Threshold"])
print("Precision:", round(best_f1["Precision"], 4))
print("Recall:", round(best_f1["Recall"], 4))
print("F1-score:", round(best_f1["F1_Score"], 4))
print("False positives:", int(best_f1["False_Positives"]))
print("False negatives:", int(best_f1["False_Negatives"]))

print("\nReport saved:", output_path)
print("Production model was NOT modified.")
print("\n========== COMPLETED ==========")
