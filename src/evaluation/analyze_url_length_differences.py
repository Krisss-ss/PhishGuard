
import pandas as pd
from collections import Counter

df = pd.read_csv("data/processed/phiusiil_cleaned.csv")

df["ActualLength"] = df["URL"].astype(str).str.len()
df["LengthDifference"] = df["ActualLength"] - df["URLLength"]

print("=" * 65)
print("URL LENGTH DIFFERENCE ANALYSIS")
print("=" * 65)

print("\nLength difference distribution:")
print(df["LengthDifference"].value_counts().sort_index().to_string())

print("\nMost common differences:")
print(df["LengthDifference"].value_counts().head(15))

print("\nMatch percentage:",
      round((df["LengthDifference"] == 0).mean() * 100, 2), "%")

print("\nBy URL ending:")

df["EndsWithSlash"] = df["URL"].astype(str).str.endswith("/")

print(
    df.groupby("EndsWithSlash")["LengthDifference"]
    .agg(["count", "mean", "median", "min", "max"])
)

print("\nBy URL scheme:")

df["Scheme"] = df["URL"].str.extract(r"^(https?://)", expand=False)

print(
    df.groupby("Scheme", dropna=False)["LengthDifference"]
    .agg(["count", "mean", "median", "min", "max"])
)

print("\nSample mismatches:")

mismatches = df[df["LengthDifference"] != 0].sample(
    min(15, (df["LengthDifference"] != 0).sum()),
    random_state=42
)

for _, row in mismatches.iterrows():
    print("\nURL:", row["URL"])
    print("Actual length:", row["ActualLength"])
    print("Dataset length:", row["URLLength"])
    print("Difference:", row["LengthDifference"])

