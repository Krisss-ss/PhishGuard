import os
import sys
import numpy as np
import pandas as pd

# Allow importing the feature extractor.
sys.path.append(os.path.abspath("src/features"))

from phiusiil_url_extractor import extract_phiusiil_url_features
from feature_config import PHIUSIIL_URL_FEATURES


DATASET_PATH = "data/raw/phiusiil.csv"
SAMPLE_SIZE = 2000
RANDOM_STATE = 42
TOLERANCE = 1e-6


def values_match(original, calculated, feature):
    """Compare original and calculated feature values."""

    if pd.isna(original) or pd.isna(calculated):
        return False

    if feature == "TLD":
        return str(original).strip().lower() == str(calculated).strip().lower()

    try:
        original_value = float(original)
        calculated_value = float(calculated)

        # Dataset ratios are rounded to 3 decimal places.
        if "Ratio" in feature:
            return round(original_value, 3) == round(calculated_value, 3)

        return bool(
            np.isclose(
                original_value,
                calculated_value,
                atol=TOLERANCE,
                rtol=TOLERANCE
            )
        )

    except (ValueError, TypeError):
        return str(original) == str(calculated)

def main():
    print("=" * 75)
    print("PHIUSIIL URL FEATURE VALIDATION")
    print("=" * 75)

    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found: {DATASET_PATH}")
        return

    df = pd.read_csv(DATASET_PATH)

    required_columns = ["URL"] + PHIUSIIL_URL_FEATURES
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        print("Missing columns:", missing_columns)
        return

    sample = df.sample(
        n=min(SAMPLE_SIZE, len(df)),
        random_state=RANDOM_STATE
    )

    matches = {feature: 0 for feature in PHIUSIIL_URL_FEATURES}
    totals = {feature: 0 for feature in PHIUSIIL_URL_FEATURES}
    mismatches = {feature: [] for feature in PHIUSIIL_URL_FEATURES}

    extraction_errors = 0

    print(f"\nDataset rows: {len(df)}")
    print(f"Validation samples: {len(sample)}")
    print("\nComparing features...\n")

    for _, row in sample.iterrows():
        try:
            calculated_features = extract_phiusiil_url_features(row["URL"])
        except Exception:
            extraction_errors += 1
            continue

        for feature in PHIUSIIL_URL_FEATURES:
            original = row[feature]
            calculated = calculated_features.get(feature)

            totals[feature] += 1

            if values_match(original, calculated, feature):
                matches[feature] += 1
            elif len(mismatches[feature]) < 3:
                mismatches[feature].append({
                    "URL": row["URL"],
                    "Dataset": original,
                    "Calculated": calculated
                })

    print("=" * 75)
    print("FEATURE MATCHING RESULTS")
    print("=" * 75)

    for feature in PHIUSIIL_URL_FEATURES:
        total = totals[feature]
        matched = matches[feature]

        accuracy = (matched / total * 100) if total else 0

        print(
            f"{feature:30s} "
            f"{matched:5d}/{total:<5d} "
            f"({accuracy:6.2f}%)"
        )

    print("\n" + "=" * 75)
    print("MISMATCH EXAMPLES")
    print("=" * 75)

    for feature in PHIUSIIL_URL_FEATURES:
        examples = mismatches[feature]

        if examples:
            print(f"\nFeature: {feature}")

            for example in examples:
                print("URL:", example["URL"])
                print("Dataset value:", example["Dataset"])
                print("Calculated value:", example["Calculated"])

    total_matches = sum(matches.values())
    total_comparisons = sum(totals.values())

    overall_accuracy = (
        total_matches / total_comparisons * 100
        if total_comparisons else 0
    )

    print("\n" + "=" * 75)
    print("SUMMARY")
    print("=" * 75)
    print(f"Extraction errors: {extraction_errors}")
    print(f"Total feature comparisons: {total_comparisons}")
    print(f"Total matches: {total_matches}")
    print(f"Overall matching percentage: {overall_accuracy:.2f}%")
    print("=" * 75)


if __name__ == "__main__":
    main()
