
import pandas as pd
from sklearn.metrics import roc_auc_score

# Load the same domain-level full-feature split
X_train = pd.read_csv(
    "data/processed/phiusiil_domain_full_X_train.csv"
)

X_test = pd.read_csv(
    "data/processed/phiusiil_domain_full_X_test.csv"
)

y_train = pd.read_csv(
    "data/processed/phiusiil_domain_train_y.csv"
).squeeze("columns")

y_test = pd.read_csv(
    "data/processed/phiusiil_domain_test_y.csv"
).squeeze("columns")


results = []

for column in X_train.columns:

    # Skip free-text Title for this individual-feature audit
    if column == "Title":
        continue

    train_feature = X_train[column]
    test_feature = X_test[column]

    try:

        if pd.api.types.is_numeric_dtype(train_feature):

            # Use training median to fill missing values
            median_value = train_feature.median()

            train_values = train_feature.fillna(median_value)
            test_values = test_feature.fillna(median_value)

        else:

            # Encode categories using training-set phishing rates
            train_values = train_feature.fillna("MISSING").astype(str)
            test_values = test_feature.fillna("MISSING").astype(str)

            category_rates = pd.DataFrame({
                "category": train_values,
                "target": y_train
            }).groupby("category")["target"].mean()

            train_values = train_values.map(category_rates)
            test_values = test_values.map(category_rates)

            # Unseen categories receive the training average
            test_values = test_values.fillna(y_train.mean())

        auc = roc_auc_score(y_test, test_values)

        # AUC below 0.5 means the opposite direction is more predictive
        auc = max(auc, 1 - auc)

        results.append({
            "Feature": column,
            "Individual_ROC_AUC": auc
        })

    except Exception as error:
        print(f"Could not evaluate {column}: {error}")


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Individual_ROC_AUC",
    ascending=False
)

print("\n" + "=" * 65)
print("INDIVIDUAL FEATURE PREDICTIVE POWER")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/individual_feature_audit.csv",
    index=False
)

print("\nReport saved to:")
print("reports/individual_feature_audit.csv")

print("\nFeatures with individual ROC-AUC >= 0.95:")

print(
    results_df[
        results_df["Individual_ROC_AUC"] >= 0.95
    ].to_string(index=False)
)
