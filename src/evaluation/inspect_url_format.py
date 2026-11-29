
import pandas as pd
from collections import Counter

df = pd.read_csv("data/processed/phiusiil_cleaned.csv")

print("=" * 65)
print("URL FORMAT INSPECTION")
print("=" * 65)

print("\nDataset dimensions:", df.shape)

print("\nURL examples:")
for url in df["URL"].sample(15, random_state=42):
    print(repr(url))

print("\nURL character frequency:")
all_urls = "".join(df["URL"].dropna().astype(str).tolist())
for char, count in Counter(all_urls).most_common(30):
    print(repr(char), count)

print("\nMissing URLs:", df["URL"].isna().sum())

print("\nURLs with leading/trailing whitespace:",
      (df["URL"].astype(str) != df["URL"].astype(str).str.strip()).sum())

print("\nURLs ending with slash:",
      df["URL"].astype(str).str.endswith("/").sum())

print("\nURLs containing uppercase letters:",
      df["URL"].astype(str).str.contains(r"[A-Z]", regex=True).sum())
