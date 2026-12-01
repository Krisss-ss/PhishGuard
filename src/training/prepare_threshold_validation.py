import os
import pandas as pd

from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
VALIDATION_RANDOM_STATE = 43

URL_FEATURES = [
    "URLLength", "DomainLength", "IsDomainIP", "TLD",
    "TLDLength", "NoOfSubDomain", "HasObfuscation",
    "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL",
    "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL",
    "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL", "IsHTTPS"
]

os.makedirs("data/processed", exist_ok=True)

print("\n========== PREPARING VALIDATION DATA ==========")

df = pd.read_csv("data/processed/phiusiil_cleaned.csv")

domains = (
    df["Domain"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
)

missing_mask = domains.eq("")
domains.loc[missing_mask] = [
    f"missing_domain_row_{i}"
    for i in df.index[missing_mask]
]

group_data = pd.DataFrame({
    "domain": domains,
    "target": df["label"].to_numpy()
})

domain_labels = group_data.groupby("domain")["target"].agg(
    lambda values: values.mode().iloc[0]
)

# Reproduce the original domain-level 80/20 split.
development_domains, test_domains = train_test_split(
    domain_labels.index.to_numpy(),
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=domain_labels.to_numpy()
)

# Split only the original development domains.
fit_domains, validation_domains = train_test_split(
    development_domains,
    test_size=0.25,
    random_state=VALIDATION_RANDOM_STATE,
    stratify=domain_labels.loc[development_domains].to_numpy()
)

fit_mask = domains.isin(fit_domains)
validation_mask = domains.isin(validation_domains)
test_mask = domains.isin(test_domains)

fit_df = df.loc[fit_mask].copy()
validation_df = df.loc[validation_mask].copy()
test_df = df.loc[test_mask].copy()

# Verify that all three domain groups are separate.
fit_set = set(fit_domains)
validation_set = set(validation_domains)
test_set = set(test_domains)

assert not (fit_set & validation_set)
assert not (fit_set & test_set)
assert not (validation_set & test_set)

# Verify that the recreated test set matches the existing test labels.
original_test_y = pd.read_csv(
    "data/processed/phiusiil_domain_test_y.csv"
).iloc[:, 0].reset_index(drop=True)

recreated_test_y = test_df["label"].reset_index(drop=True)

assert original_test_y.equals(recreated_test_y), (
    "Recreated test labels do not match the original test set!"
)

# Save separate tuning files. Existing files remain untouched.
splits = {
    "train_tuned": fit_df,
    "validation_tuned": validation_df
}

for split_name, split_df in splits.items():

    split_df[URL_FEATURES].to_csv(
        f"data/processed/phiusiil_domain_url_X_{split_name}.csv",
        index=False
    )

    split_df[["label"]].to_csv(
        f"data/processed/phiusiil_domain_{split_name}_y.csv",
        index=False
    )

print("\nDomain counts:")
print("Training:", len(fit_set))
print("Validation:", len(validation_set))
print("Testing:", len(test_set))

print("\nRecord counts:")
print("Training:", len(fit_df))
print("Validation:", len(validation_df))
print("Testing:", len(test_df))

print("\nTraining labels:")
print(fit_df["label"].value_counts().sort_index())

print("\nValidation labels:")
print(validation_df["label"].value_counts().sort_index())

print("\nOriginal test labels:")
print(original_test_y.value_counts().sort_index())

print("\nTest set reproduction: VERIFIED")
print("Domain overlap: ZERO")
print("Existing test files: NOT MODIFIED")
print("Existing production model: NOT MODIFIED")

print("\n========== COMPLETED ==========")
