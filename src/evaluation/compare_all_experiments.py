import pandas as pd
import os

os.makedirs("reports", exist_ok=True)

files = {
    "Original Models": "reports/model_comparison.csv",
    "Domain Models": "reports/phiusiil_domain_comparison.csv",
    "Without Similarity": "reports/domain_without_similarity_comparison.csv",
    "Feature Ablation": "reports/feature_ablation_comparison.csv",
    "Reduced Features": "reports/reduced_feature_comparison.csv"
}

all_results = []

for experiment, file_path in files.items():

    if not os.path.exists(file_path):
        print("File not found:", file_path)
        continue

    df = pd.read_csv(file_path)

    df["Experiment"] = experiment

    all_results.append(df)

if not all_results:
    raise ValueError("No experiment reports were found!")

combined = pd.concat(
    all_results,
    ignore_index=True,
    sort=False
)

combined.to_csv(
    "reports/all_experiments_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("ALL EXPERIMENTS COMPARISON")
print("=" * 70)

print(combined.to_string(index=False))

print("\nConsolidated report saved:")
print("reports/all_experiments_comparison.csv")