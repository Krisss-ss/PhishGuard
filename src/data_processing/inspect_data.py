
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"


def inspect_dataset(filename, target_column):

    path = RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    print("\n" + "=" * 60)
    print(f"DATASET: {filename}")
    print("=" * 60)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nTarget distribution:")
    print(df[target_column].value_counts(dropna=False))

    print("\nFirst five records:")
    print(df.head())


if __name__ == "__main__":

    inspect_dataset(
        "uci_phishing.csv",
        "Result"
    )

    inspect_dataset(
        "phiusiil.csv",
        "label"
    )

