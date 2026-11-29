
import pandas as pd
import os

# ==========================================
# 1. CREATE PROCESSED DATA FOLDER
# ==========================================

os.makedirs("data/processed", exist_ok=True)


# ==========================================
# 2. LOAD RAW DATASETS
# ==========================================

uci = pd.read_csv("data/raw/uci_phishing.csv")
phiusiil = pd.read_csv("data/raw/phiusiil.csv")

print("========== ORIGINAL DATASET INFORMATION ==========")

print("UCI Shape:", uci.shape)
print("PhiUSIIL Shape:", phiusiil.shape)


# ==========================================
# 3. REMOVE DUPLICATE RECORDS
# ==========================================

print("\n========== REMOVING DUPLICATES ==========")

print("UCI duplicates:", uci.duplicated().sum())
print("PhiUSIIL duplicates:", phiusiil.duplicated().sum())

uci = uci.drop_duplicates().copy()
phiusiil = phiusiil.drop_duplicates().copy()

print("UCI shape after removing duplicates:", uci.shape)
print("PhiUSIIL shape after removing duplicates:", phiusiil.shape)


# ==========================================
# 4. HANDLE MISSING VALUES
# ==========================================

print("\n========== MISSING VALUE CHECK ==========")

print("UCI missing values:", uci.isnull().sum().sum())
print("PhiUSIIL missing values:", phiusiil.isnull().sum().sum())

# Remove rows with missing target labels.
uci = uci.dropna(subset=["Result"]).copy()
phiusiil = phiusiil.dropna(subset=["label"]).copy()

# Do not impute feature values before splitting.
# If missing features exist, handle them later
# using a training-only preprocessing pipeline.


# ==========================================
# 5. STANDARDIZE TARGET LABELS
# ==========================================

print("\n========== STANDARDIZING TARGET LABELS ==========")

# Standard convention:
# 1 = Phishing
# 0 = Legitimate

# UCI:
# -1 = Phishing
#  1 = Legitimate

uci["Result"] = uci["Result"].map({
    -1: 1,
     1: 0
})

# PhiUSIIL:
# 0 = Phishing
# 1 = Legitimate

phiusiil["label"] = phiusiil["label"].map({
    0: 1,
    1: 0
})

# Check for unexpected or unmapped labels.
if uci["Result"].isnull().any():
    raise ValueError("Unexpected target values in UCI dataset.")

if phiusiil["label"].isnull().any():
    raise ValueError("Unexpected target values in PhiUSIIL dataset.")


# ==========================================
# 6. DISPLAY FINAL CLASS DISTRIBUTION
# ==========================================

print("\n========== UCI CLASS DISTRIBUTION ==========")

print(uci["Result"].value_counts().rename({
    0: "Legitimate",
    1: "Phishing"
}))

print("\n========== PHIUSIIL CLASS DISTRIBUTION ==========")

print(phiusiil["label"].value_counts().rename({
    0: "Legitimate",
    1: "Phishing"
}))


# ==========================================
# 7. SAVE PROCESSED DATASETS
# ==========================================

uci.to_csv(
    "data/processed/uci_cleaned.csv",
    index=False
)

phiusiil.to_csv(
    "data/processed/phiusiil_cleaned.csv",
    index=False
)


# ==========================================
# 8. FINAL OUTPUT
# ==========================================

print("\n========== PREPROCESSING COMPLETED ==========")

print("UCI cleaned dataset:", uci.shape)
print("PhiUSIIL cleaned dataset:", phiusiil.shape)

print("\nFiles saved successfully:")
print("data/processed/uci_cleaned.csv")
print("data/processed/phiusiil_cleaned.csv")
