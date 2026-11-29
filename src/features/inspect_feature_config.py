import pandas as pd
from feature_config import (
    UCI_URL_FEATURES,
    PHIUSIIL_URL_FEATURES,
    UCI_TARGET,
    PHIUSIIL_TARGET
)

uci = pd.read_csv("data/processed/uci_cleaned.csv")
phiusiil = pd.read_csv("data/processed/phiusiil_cleaned.csv")

print("=" * 55)
print("PHISHGUARD FEATURE CONFIGURATION")
print("=" * 55)

print("\nUCI URL FEATURES:")
for feature in UCI_URL_FEATURES:
    print("-", feature)

print("\nPhiUSIIL URL FEATURES:")
for feature in PHIUSIIL_URL_FEATURES:
    print("-", feature)

# Check whether configured columns exist
missing_uci = set(UCI_URL_FEATURES) - set(uci.columns)
missing_phiusiil = set(PHIUSIIL_URL_FEATURES) - set(phiusiil.columns)

print("\n========== VALIDATION ==========")

print("Missing UCI features:", missing_uci)
print("Missing PhiUSIIL features:", missing_phiusiil)

if missing_uci or missing_phiusiil:
    raise ValueError("Some configured features are missing!")

print("\nUCI URL feature count:", len(UCI_URL_FEATURES))
print("PhiUSIIL URL feature count:", len(PHIUSIIL_URL_FEATURES))

print("\nFeature configuration validated!")
