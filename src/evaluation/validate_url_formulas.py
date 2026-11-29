
import pandas as pd
import re

df = pd.read_csv("data/processed/phiusiil_cleaned.csv")
sample = df.sample(n=2000, random_state=42)

def candidates(url):
    url = str(url)

    no_scheme = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)
    no_www = re.sub(r"^www\.", "", no_scheme, flags=re.IGNORECASE)

    versions = {
        "Original": url,
        "No_Scheme": no_scheme,
        "No_Scheme_No_WWW": no_www,
    }

    results = {}

    for name, value in versions.items():
        letters = sum(c.isalpha() for c in value)

        results[f"{name}_Length"] = len(value)
        results[f"{name}_Letters"] = letters
        results[f"{name}_LetterRatio"] = (
            letters / len(value) if value else 0
        )

    return results


features = [
    "URLLength",
    "NoOfLettersInURL",
    "LetterRatioInURL"
]

matches = {feature: {} for feature in features}

for _, row in sample.iterrows():

    calculated = candidates(row["URL"])

    for candidate_name, value in calculated.items():

        if candidate_name.endswith("_Length"):
            feature = "URLLength"

        elif candidate_name.endswith("_Letters"):
            feature = "NoOfLettersInURL"

        else:
            feature = "LetterRatioInURL"

        actual = float(row[feature])

        if abs(value - actual) < 0.001:
            matches[feature][candidate_name] = (
                matches[feature].get(candidate_name, 0) + 1
            )

print("\n" + "=" * 65)
print("CANDIDATE FORMULA MATCH RESULTS")
print("=" * 65)

for feature in features:
    print(f"\n{feature}")

    for candidate, count in sorted(
        matches[feature].items(),
        key=lambda item: item[1],
        reverse=True
    ):
        percentage = count / len(sample) * 100

        print(
            f"{candidate:35s} "
            f"{percentage:.2f}%"
        )

print("\nValidation completed.")
