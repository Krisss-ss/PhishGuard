
import pandas as pd

from feature_config import (
    UCI_URL_FEATURES,
    UCI_NON_URL_FEATURES,
    PHIUSIIL_URL_FEATURES,
    PHIUSIIL_NON_URL_FEATURES,
    UCI_TARGET,
    PHIUSIIL_TARGET
)

uci = pd.read_csv("data/processed/uci_cleaned.csv")
phiusiil = pd.read_csv("data/processed/phiusiil_cleaned.csv")

def validate_features(df, url_features, other_features, target, name):

    configured = url_features + other_features

    missing = set(configured + [target]) - set(df.columns)
    duplicated = len(configured) != len(set(configured))

    print(f"\n========== {name} ==========")
    print("Total configured features:", len(configured))
    print("URL features:", len(url_features))
    print("Other features:", len(other_features))
    print("Target:", target)
    print("Missing columns:", missing)
    print("Duplicate feature names:", duplicated)

    if missing:
        raise ValueError(f"{name}: Missing columns detected")

    if duplicated:
        raise ValueError(f"{name}: Duplicate feature names detected")

    print("Validation successful!")


validate_features(
    uci,
    UCI_URL_FEATURES,
    UCI_NON_URL_FEATURES,
    UCI_TARGET,
    "UCI"
)

validate_features(
    phiusiil,
    PHIUSIIL_URL_FEATURES,
    PHIUSIIL_NON_URL_FEATURES,
    PHIUSIIL_TARGET,
    "PhiUSIIL"
)

print("\nAll feature configurations validated!")
