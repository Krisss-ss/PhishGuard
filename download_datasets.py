
from pathlib import Path
import pandas as pd

from ucimlrepo import fetch_ucirepo

# Project directories
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_uci_phishing():
    """Download original UCI Phishing Websites dataset."""

    print("\nDownloading UCI Phishing Websites...")

    dataset = fetch_ucirepo(id=327)

    X = dataset.data.features.copy()
    y = dataset.data.targets.iloc[:, 0].copy()

    df = X.copy()
    df["Result"] = y

    output = RAW_DIR / "uci_phishing.csv"
    df.to_csv(output, index=False)

    print("UCI dataset downloaded.")
    print("Shape:", df.shape)
    print("Saved:", output)


def download_phiusiil():
    """Download PhiUSIIL URL dataset."""

    print("\nDownloading PhiUSIIL dataset...")

    dataset = fetch_ucirepo(id=967)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # Preserve the original feature columns.
    # Add target column without changing its values.
    df = X.copy()

    for column in y.columns:
        df[column] = y[column].values

    output = RAW_DIR / "phiusiil.csv"
    df.to_csv(output, index=False)

    print("PhiUSIIL dataset downloaded.")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Saved:", output)


if __name__ == "__main__":

    download_uci_phishing()
    download_phiusiil()

    print("\nBoth datasets downloaded successfully!")
