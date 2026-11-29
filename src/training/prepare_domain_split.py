
import os
import pandas as pd

from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.20

os.makedirs("data/processed", exist_ok=True)


def prepare_phiusiil_domain_split():

    print("\n========== PHIUSIIL DOMAIN-LEVEL SPLIT ==========")

    # Load complete processed dataset
    df = pd.read_csv("data/processed/phiusiil_cleaned.csv")

    # Check required columns
    if "Domain" not in df.columns or "label" not in df.columns:
        raise ValueError("Domain or label column is missing!")

    # Normalize domain names
    domains = df["Domain"].fillna("").astype(str).str.strip().str.lower()

    # Give missing domains separate groups
    missing_mask = domains.eq("")
    domains.loc[missing_mask] = [
        f"missing_domain_row_{i}"
        for i in df.index[missing_mask]
    ]

    # Determine majority label for each domain
    group_data = pd.DataFrame({
        "domain": domains,
        "target": df["label"].to_numpy()
    })

    domain_labels = group_data.groupby("domain")["target"].agg(
        lambda values: values.mode().iloc[0]
    )

    # Count domains with conflicting labels
    domain_label_counts = group_data.groupby("domain")["target"].nunique()
    conflicting_domains = int((domain_label_counts > 1).sum())

    # Split domains, not individual rows
    train_domains, test_domains = train_test_split(
        domain_labels.index.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=domain_labels.to_numpy()
    )

    train_mask = domains.isin(train_domains)
    test_mask = domains.isin(test_domains)

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    # Verify domain separation
    train_domain_set = set(domains.loc[train_mask])
    test_domain_set = set(domains.loc[test_mask])

    overlap = train_domain_set.intersection(test_domain_set)

    print("Total records:", len(df))
    print("Unique domains:", domains.nunique())
    print("Domains with conflicting labels:", conflicting_domains)
    print("Training domains:", len(train_domain_set))
    print("Testing domains:", len(test_domain_set))
    print("Overlapping domains:", len(overlap))

    print("\nTraining records:", len(train_df))
    print("Testing records:", len(test_df))

    print("\nTraining class distribution:")
    print(train_df["label"].value_counts().sort_index())

    print("\nTesting class distribution:")
    print(test_df["label"].value_counts().sort_index())

    if overlap:
        raise ValueError("Domain leakage detected!")

    print("\nDomain separation successful!")

    # URL-only and full-feature columns
    url_features = [
        "URLLength", "DomainLength", "IsDomainIP", "TLD",
        "TLDLength", "NoOfSubDomain", "HasObfuscation",
        "NoOfObfuscatedChar", "ObfuscationRatio",
        "NoOfLettersInURL", "LetterRatioInURL",
        "NoOfDegitsInURL", "DegitRatioInURL",
        "NoOfEqualsInURL", "NoOfQMarkInURL",
        "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
        "SpacialCharRatioInURL", "IsHTTPS"
    ]

    non_url_features = [
        "URLSimilarityIndex", "CharContinuationRate",
        "TLDLegitimateProb", "URLCharProb", "LineOfCode",
        "LargestLineLength", "HasTitle", "Title",
        "DomainTitleMatchScore", "URLTitleMatchScore",
        "HasFavicon", "Robots", "IsResponsive",
        "NoOfURLRedirect", "NoOfSelfRedirect",
        "HasDescription", "NoOfPopup", "NoOfiFrame",
        "HasExternalFormSubmit", "HasSocialNet",
        "HasSubmitButton", "HasHiddenFields",
        "HasPasswordField", "Bank", "Pay", "Crypto",
        "HasCopyrightInfo", "NoOfImage", "NoOfCSS",
        "NoOfJS", "NoOfSelfRef", "NoOfEmptyRef",
        "NoOfExternalRef"
    ]

    # Save URL-only split
    for split_name, split_df in [
        ("train", train_df),
        ("test", test_df)
    ]:

        split_df[url_features].to_csv(
            f"data/processed/phiusiil_domain_url_X_{split_name}.csv",
            index=False
        )

        split_df[non_url_features + url_features].to_csv(
            f"data/processed/phiusiil_domain_full_X_{split_name}.csv",
            index=False
        )

        split_df[["label"]].to_csv(
            f"data/processed/phiusiil_domain_{split_name}_y.csv",
            index=False
        )

    print("\nDomain-level split files saved successfully!")


if __name__ == "__main__":
    prepare_phiusiil_domain_split()
