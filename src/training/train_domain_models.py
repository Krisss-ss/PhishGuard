
import os
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

RANDOM_STATE = 42


def load_domain_data(feature_type):

    X_train = pd.read_csv(
        f"data/processed/phiusiil_domain_{feature_type}_X_train.csv"
    )

    X_test = pd.read_csv(
        f"data/processed/phiusiil_domain_{feature_type}_X_test.csv"
    )

    y_train = pd.read_csv(
        "data/processed/phiusiil_domain_train_y.csv"
    ).squeeze("columns")

    y_test = pd.read_csv(
        "data/processed/phiusiil_domain_test_y.csv"
    ).squeeze("columns")

    return X_train, X_test, y_train, y_test


def create_preprocessor(X):

    categorical_columns = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    text_columns = []

    if "Title" in categorical_columns:
        text_columns.append("Title")
        categorical_columns.remove("Title")

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    transformers = []

    if numerical_columns:
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False))
        ])

        transformers.append((
            "numerical",
            numerical_pipeline,
            numerical_columns
        ))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns
        ))

    if text_columns:
        transformers.append((
            "title_text",
            TfidfVectorizer(
                max_features=3000,
                min_df=2,
                stop_words="english"
            ),
            "Title"
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def get_models():

    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_depth=20,
            min_samples_leaf=2
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=50,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1
        )
    }


def train_and_evaluate(feature_type):

    print("\n" + "=" * 60)
    print(f"PHIUSIIL DOMAIN-LEVEL | {feature_type.upper()}")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_domain_data(
        feature_type
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Input features:", X_train.shape[1])

    if len(X_train) != len(y_train):
        raise ValueError("Training feature and label counts do not match!")

    if len(X_test) != len(y_test):
        raise ValueError("Testing feature and label counts do not match!")

    preprocessor = create_preprocessor(X_train)

    models = get_models()
    results = []

    for model_name, classifier in models.items():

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

        # Save separately from original models
        model_path = (
            f"models/phiusiil_domain_{feature_type}_"
            f"{model_name.lower()}.joblib"
        )

        joblib.dump(pipeline, model_path)

        print("Model saved:", model_path)

        results.append({
            "Dataset": "PhiUSIIL",
            "Validation": "Domain-level",
            "Feature_Type": feature_type,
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

    for feature_type in ["url", "full"]:

        results = train_and_evaluate(feature_type)
        all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        "reports/phiusiil_domain_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("DOMAIN-LEVEL MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.sort_values(
            by="F1_Score",
            ascending=False
        ).to_string(index=False)
    )

    print("\nResults saved to reports/phiusiil_domain_comparison.csv")
    print("All domain-level models trained successfully!")
