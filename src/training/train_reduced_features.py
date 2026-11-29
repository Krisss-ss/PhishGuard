import pandas as pd

from train_domain_models import (
    load_domain_data,
    create_preprocessor,
    get_models
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

import joblib
import os

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Features to investigate by removing
SUSPICIOUS_FEATURES = [
    "URLSimilarityIndex",
    "LineOfCode",
    "NoOfExternalRef",
    "NoOfImage",
    "NoOfSelfRef",
    "NoOfJS",
    "NoOfCSS"
]

# Load domain-level full-feature dataset
X_train, X_test, y_train, y_test = load_domain_data("full")

# Remove suspicious features
X_train = X_train.drop(
    columns=SUSPICIOUS_FEATURES,
    errors="ignore"
)

X_test = X_test.drop(
    columns=SUSPICIOUS_FEATURES,
    errors="ignore"
)

print("Remaining training features:", X_train.shape[1])
print("Remaining testing features:", X_test.shape[1])

# Prepare preprocessing pipeline
preprocessor = create_preprocessor(X_train)

models = get_models()

results = []

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    from sklearn.pipeline import Pipeline

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": auc
    })

    filename = (
        f"models/phiusiil_domain_reduced_{model_name.lower()}.joblib"
    )

    joblib.dump(pipeline, filename)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/reduced_feature_comparison.csv",
    index=False
)

print("\nReduced-feature experiment completed!")
print(results_df.to_string(index=False))

print("\nReport saved to:")
print("reports/reduced_feature_comparison.csv")