
import os
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from train_domain_models import (
    load_domain_data,
    create_preprocessor,
    get_models
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

FEATURE_GROUPS = {
    "A": ["URLSimilarityIndex"],

    "B": [
        "URLSimilarityIndex",
        "TLDLegitimateProb",
        "URLCharProb",
        "CharContinuationRate"
    ],

    "C": [
        "URLSimilarityIndex",
        "TLDLegitimateProb",
        "URLCharProb",
        "CharContinuationRate",
        "DomainTitleMatchScore",
        "URLTitleMatchScore"
    ]
}


def run_experiment(experiment_name, removed_features):

    print("\n" + "=" * 65)
    print(f"EXPERIMENT {experiment_name}")
    print("=" * 65)

    X_train, X_test, y_train, y_test = load_domain_data("full")

    X_train = X_train.drop(
        columns=removed_features,
        errors="ignore"
    )

    X_test = X_test.drop(
        columns=removed_features,
        errors="ignore"
    )

    print("Removed features:", removed_features)
    print("Remaining features:", X_train.shape[1])

    preprocessor = create_preprocessor(X_train)

    results = []

    for model_name, classifier in get_models().items():

        print(f"\nTraining {model_name}...")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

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
        auc = roc_auc_score(y_test, y_prob)

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")
        print(f"ROC-AUC  : {auc:.4f}")

        model_path = (
            f"models/phiusiil_ablation_{experiment_name}_"
            f"{model_name.lower()}.joblib"
        )

        joblib.dump(pipeline, model_path)

        results.append({
            "Experiment": experiment_name,
            "Removed_Features": ", ".join(removed_features),
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "ROC_AUC": auc
        })

    return results


if __name__ == "__main__":

    all_results = []

    for experiment_name, removed_features in FEATURE_GROUPS.items():

        results = run_experiment(
            experiment_name,
            removed_features
        )

        all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        "reports/feature_ablation_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FEATURE ABLATION COMPARISON")
    print("=" * 65)

    print(
        results_df.sort_values(
            by="F1_Score",
            ascending=False
        ).to_string(index=False)
    )

    print("\nSaved: reports/feature_ablation_comparison.csv")
