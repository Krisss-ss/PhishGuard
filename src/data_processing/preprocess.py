
import pandas as pd
import os

# Create output directory
os.makedirs("data/processed", exist_ok=True)

# Load original datasets
uci = pd.read_csv("data/raw/uci_phishing.csv")
phiusiil = pd.read_csv("data/raw/phiusiil.csv")

print("=" * 55)
print("PHISHGUARD DATA PREPROCESSING")
print("=" * 55)

# --------------------------------------------------
# 1. UCI DATASET
# --------------------------------------------------

print("\n========== UCI DATASET ==========")
print("Original shape:", uci.shape)

# Remove rows only if target is missing
uci = uci.dropna(subset=["Result"]).copy()

# Standardize labels:
# Original -1 = Phishing, 1 = Legitimate
# New      1  = Phishing, 0 = Legitimate
uci["Result"] = uci["Result"].map({
    -1: 1,
     1: 0
})

if uci["Result"].isnull().any():
    raise ValueError("Unexpected target values in UCI dataset.")

print("Rows retained:", len(uci))
print("\nUCI class distribution:")
print(uci["Result"].value_counts().rename({
    0: "Legitimate",
    1: "Phishing"
}))

# --------------------------------------------------
# 2. PHIUSIIL DATASET
# --------------------------------------------------

print("\n========== PHIUSIIL DATASET ==========")
print("Original shape:", phiusiil.shape)

phiusiil = phiusiil.dropna(subset=["label"]).copy()

# Original 0 = Phishing, 1 = Legitimate
# New      1 = Phishing, 0 = Legitimate
phiusiil["label"] = phiusiil["label"].map({
    0: 1,
    1: 0
})

if phiusiil["label"].isnull().any():
    raise ValueError("Unexpected target values in PhiUSIIL dataset.")

print("Rows retained:", len(phiusiil))
print("\nPhiUSIIL class distribution:")
print(phiusiil["label"].value_counts().rename({
    0: "Legitimate",
    1: "Phishing"
}))

# --------------------------------------------------
# 3. CHECK MISSING VALUES
# --------------------------------------------------

print("\n========== MISSING VALUE CHECK ==========")

print("UCI missing values:", uci.isnull().sum().sum())
print("PhiUSIIL missing values:", phiusiil.isnull().sum().sum())

# Feature missing values will be handled later
# using training-only preprocessing pipelines.

# --------------------------------------------------
# 4. SAVE PROCESSED DATASETS
# --------------------------------------------------

uci.to_csv("data/processed/uci_cleaned.csv", index=False)
phiusiil.to_csv("data/processed/phiusiil_cleaned.csv", index=False)

print("\n========== PREPROCESSING COMPLETED ==========")
print("UCI saved:", uci.shape)
print("PhiUSIIL saved:", phiusiil.shape)

print("\nProcessed files:")
print("1. data/processed/uci_cleaned.csv")
print("2. data/processed/phiusiil_cleaned.csv")

