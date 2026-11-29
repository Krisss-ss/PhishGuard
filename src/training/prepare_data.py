
import os
import sys
import pandas as pd

from sklearn.model_selection import train_test_split

# Import feature configuration
sys.path.append(os.path.abspath("src/features"))

from feature_config import (
    UCI_URL_FEATURES,
    UCI_NON_URL_FEATURES,
    PHIUSIIL_URL_FEATURES,
    PHIUSIIL_NON_URL_FEATURES,
    UCI_TARGET,
    PHIUSIIL_TARGET
)

RANDOM_STATE = 42
TEST_SIZE = 0.20

os.makedirs("data/processed", exist_ok=True)


def create_group_split(X, y):
    """
    Split data while keeping identical feature rows
    together in either training or testing.
    """

    # Generate group IDs from feature rows
    groups = pd.util.hash_pandas_object(
        X, index=False
    ).astype(str)

    group_data = pd.DataFrame({
        "group": groups,
        "target": y.to_numpy()
    })

    # Determine majority label for each group
    group_labels = group_data.groupby("group")["target"].agg(
        lambda values: values.mode().iloc[0]
    )

    # Split unique groups
    train_groups, test_groups = train_test_split(
        group_labels.index.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=group_labels.to_numpy()
    )

    # Assign original rows to their respective groups
    train_mask = groups.isin(train_groups)
    test_mask = groups.isin(test_groups)

    return (
        X.loc[train_mask].copy(),
        X.loc[test_mask].copy(),
        y.loc[train_mask].copy(),
        y.loc[test_mask].copy()
    )


def save_split(prefix, feature_type, X_train, X_test,
               y_train, y_test):

    X_train.to_csv(
        f"data/processed/{prefix}_{feature_type}_X_train.csv",
        index=False
    )

    X_test.to_csv(
        f"data/processed/{prefix}_{feature_type}_X_test.csv",
        index=False
    )

    y_train.to_csv(
        f"data/processed/{prefix}_{feature_type}_y_train.csv",
        index=False
    )

    y_test.to_csv(
        f"data/processed/{prefix}_{feature_type}_y_test.csv",
        index=False
    )


def display_results(feature_type, results):

    X_train, X_test, y_train, y_test = results

    print(f"\n{feature_type} split:")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting class distribution:")
    print(y_test.value_counts().sort_index())


def prepare_dataset(dataset_name, file_path, url_features,
                    other_features, target):

    print(f"\n========== {dataset_name} ==========")

    df = pd.read_csv(file_path)

    # Prepare feature sets
    X_url = df[url_features].copy()
    X_full = df[url_features + other_features].copy()
    y = df[target].copy()

    prefix = dataset_name.lower()

    print("Original dataset shape:", df.shape)
    print("URL-only features:", X_url.shape[1])
    print("Full features:", X_full.shape[1])

    # Independent URL-only group split
    url_results = create_group_split(X_url, y)

    save_split(
        prefix,
        "url",
        *url_results
    )

    # Independent full-feature group split
    full_results = create_group_split(X_full, y)

    save_split(
        prefix,
        "full",
        *full_results
    )

    # Display both results
    display_results("URL-only", url_results)
    display_results("Full-feature", full_results)

    print("\nData saved successfully!")


if __name__ == "__main__":

    prepare_dataset(
        "UCI",
        "data/processed/uci_cleaned.csv",
        UCI_URL_FEATURES,
        UCI_NON_URL_FEATURES,
        UCI_TARGET
    )

    prepare_dataset(
        "PhiUSIIL",
        "data/processed/phiusiil_cleaned.csv",
        PHIUSIIL_URL_FEATURES,
        PHIUSIIL_NON_URL_FEATURES,
        PHIUSIIL_TARGET
    )

    print("\nAll independent group-based splits completed!")
