import os
import pandas as pd

# Load the original processed dataset
df = pd.read_csv("data/processed/phiusiil_cleaned.csv")

# Features that showed unusually high predictive power
suspicious_features = [
    "URLSimilarityIndex",
    "LineOfCode",
    "NoOfExternalRef",
    "NoOfImage",
    "NoOfSelfRef",
    "NoOfJS",
    "NoOfCSS"
]

# Generate statistics separately for each class
results = []

for feature in suspicious_features:

    for label in [0, 1]:

        values = df.loc[df["label"] == label, feature]

        results.append({
            "Feature": feature,
            "Class": "Legitimate" if label == 0 else "Phishing",
            "Count": values.count(),
            "Mean": values.mean(),
            "Median": values.median(),
            "Minimum": values.min(),
            "25%": values.quantile(0.25),
            "75%": values.quantile(0.75),
            "Maximum": values.max()
        })

results_df = pd.DataFrame(results)

os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/suspicious_feature_distribution.csv",
    index=False
)

print("\n" + "=" * 75)
print("SUSPICIOUS FEATURE DISTRIBUTION BY CLASS")
print("=" * 75)

for feature in suspicious_features:

    print(f"\nFeature: {feature}")

    print(
        results_df[
            results_df["Feature"] == feature
        ].to_string(index=False)
    )

print("\nReport saved to:")
print("reports/suspicious_feature_distribution.csv")