
import os
import sys
import pandas as pd
import joblib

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

# Import the existing training functions
sys.path.append(os.path.abspath("src/training"))

from train_domain_models import (
    load_domain_data,
    create_preprocessor,
    get_models
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)


def train_without_similarity():

    print("\n" + "=" * 60)
    print("DOMAIN-LEVEL FULL FEATURES")
    print("WITHOUT URLSimilarityIndex")
    print("=" * 60)

    # Load the same domain-level full-feature split
    X_train, X_test, y_train, y_test = load_domain_data("full")

    # Remove only URLSimilarityIndex
    X_train = X_train.drop(columns=["URLSimilarityIndex"])
    X_test = X_test.drop(columns=["URLSimilarityIndex"])

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Remaining features:", X_train.shape[1])

    preprocessor = create_preprocessor(X_train)

    all_results = []

    for model_name, classifier in get_models().items():

        print(f"\nTraining {model_name}...")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_probability = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )
        auc = roc_auc_score(y_test, y_probability)

        cm = confusion_matrix(y_test, y_pred)

        print(f"\n{model_name} Results")
        print("-" * 35)
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")
        print(f"ROC-AUC  : {auc:.4f}")

        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            y_pred,
            target_names=["Legitimate", "Phishing"],
            zero_division=0
        ))

        # Save separately; do not overwrite previous models
        model_path = (
            f"models/phiusiil_domain_full_no_similarity_"
            f"{model_name.lower()}.joblib"
        )

        joblib.dump(pipeline, model_path)
        print("Model saved:", model_path)

        all_results.append({
            "Dataset": "PhiUSIIL",
            "Validation": "Domain-level",
            "Feature_Type": "Full without URLSimilarityIndex",
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "ROC_AUC": auc
        })

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        "reports/domain_without_similarity_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("RESULTS WITHOUT URLSimilarityIndex")
    print("=" * 60)

    print(
        results_df.sort_values(
            by="F1_Score",
            ascending=False
        ).to_string(index=False)
    )

    print("\nReport saved to:")
    print("reports/domain_without_similarity_comparison.csv")


if __name__ == "__main__":
    train_without_similarity()
