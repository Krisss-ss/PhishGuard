
import pandas as pd


def check_overlap(dataset, feature_type):
    prefix = dataset.lower()

    train_path = f"data/processed/{prefix}_{feature_type}_X_train.csv"
    test_path = f"data/processed/{prefix}_{feature_type}_X_test.csv"

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # Count unique feature rows shared by training and testing
    train_rows = set(
        pd.util.hash_pandas_object(train, index=False)
    )
    test_rows = set(
        pd.util.hash_pandas_object(test, index=False)
    )

    overlap = len(train_rows.intersection(test_rows))

    print(f"\n{dataset} - {feature_type.upper()}")
    print("Training rows:", len(train))
    print("Testing rows:", len(test))
    print("Identical feature rows in both sets:", overlap)

    if overlap > 0:
        print("WARNING: Potential data leakage detected!")
    else:
        print("No exact feature-row overlap found.")


if __name__ == "__main__":

    for dataset in ["UCI", "PhiUSIIL"]:
        for feature_type in ["url", "full"]:
            check_overlap(dataset, feature_type)
