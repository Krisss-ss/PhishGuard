import pandas as pd
import re

df = pd.read_csv("data/processed/phiusiil_cleaned.csv")
sample = df.sample(n=15, random_state=42)

def count_letters(value):
    return sum(c.isalpha() for c in value)

def inspect_url(url):
    url = str(url)

    # Version 1: Original URL
    original = url

    # Version 2: Remove protocol (http:// or https://)
    without_scheme = re.sub(
        r"^https?://", "", url, flags=re.IGNORECASE
    )

    # Version 3: Remove protocol and www.
    without_scheme_www = re.sub(
        r"^https?://", "", url, flags=re.IGNORECASE
    )
    without_scheme_www = re.sub(
        r"^www\.", "", without_scheme_www, flags=re.IGNORECASE
    )

    return {
        "Original_Length": len(original),
        "Without_Scheme_Length": len(without_scheme),
        "Without_Scheme_WWW_Length": len(without_scheme_www),

        "Original_Letters": count_letters(original),
        "Without_Scheme_Letters": count_letters(without_scheme),
        "Without_Scheme_WWW_Letters": count_letters(without_scheme_www)
    }

for _, row in sample.iterrows():

    calculated = inspect_url(row["URL"])

    print("\n" + "=" * 75)
    print("URL:", row["URL"])

    print("\nDataset:")
    print("URLLength:", row["URLLength"])
    print("NoOfLettersInURL:", row["NoOfLettersInURL"])
    print("LetterRatioInURL:", row["LetterRatioInURL"])

    print("\nCalculated:")
    for feature, value in calculated.items():
        print(f"{feature}: {value}")