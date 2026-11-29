
import pandas as pd

datasets = {
    "UCI": ("data/processed/uci_cleaned.csv", "Result"),
    "PhiUSIIL": ("data/processed/phiusiil_cleaned.csv", "label")
}

for name, (path, target) in datasets.items():
    print(f"\n{'=' * 60}")
    print(f"{name} DATASET")
    print("=" * 60)

    df = pd.read_csv(path)

    print("\nShape:", df.shape)

    print("\nTarget distribution:")
    print(df[target].value_counts())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    print("\nNumber of unique values per column:")
    print(df.nunique().to_string())

    if name == "PhiUSIIL":
        print("\nSample URL values:")
        print(df["URL"].head(5).to_string())

        print("\nSample Domain values:")
        print(df["Domain"].head(5).to_string())

print("\nFeature inspection completed!")
