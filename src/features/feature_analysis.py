
import pandas as pd

# Load processed datasets
uci = pd.read_csv("data/processed/uci_cleaned.csv")
phiusiil = pd.read_csv("data/processed/phiusiil_cleaned.csv")

print("=" * 65)
print("PHISHGUARD FEATURE ANALYSIS")
print("=" * 65)

# UCI feature analysis
print("\n========== UCI FEATURES ==========")

for column in uci.columns:
    if column == "Result":
        continue

    print(
        f"{column:35} "
        f"Data type: {str(uci[column].dtype):10} "
        f"Unique values: {uci[column].nunique():6} "
        f"Sample values: {uci[column].drop_duplicates().head(5).tolist()}"
    )

# PhiUSIIL feature analysis
print("\n========== PHIUSIIL FEATURES ==========")

for column in phiusiil.columns:
    if column == "label":
        continue

    print(
        f"{column:35} "
        f"Data type: {str(phiusiil[column].dtype):10} "
        f"Unique values: {phiusiil[column].nunique():6} "
        f"Sample values: {phiusiil[column].drop_duplicates().head(5).tolist()}"
    )

print("\nFeature analysis completed!")
