

import re
import ipaddress
from urllib.parse import urlparse

import tldextract


def extract_phiusiil_url_features(url):
    """
    Extract the 19 URL-based features used by the PhiUSIIL dataset.

    Some calculations are empirically matched against the original
    dataset. A few remain approximations because the original
    feature-generation source code is unavailable.
    """

    # Validate input
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please provide a valid URL.")

    url = url.strip()

    # Add a default scheme if one is not provided.
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url

    parsed = urlparse(url)

    hostname = (parsed.hostname or "").lower()

    if not hostname:
        raise ValueError("Invalid URL: hostname is missing.")

    # Domain and IP features
    try:
        ipaddress.ip_address(hostname)
        is_ip = 1

    except ValueError:
        domain_pattern = (
            r"(?:[a-zA-Z0-9]"
            r"(?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)"
            r"(?:\.(?:[a-zA-Z0-9]"
            r"(?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?))*\.?"
        )

        if not re.fullmatch(domain_pattern, hostname):
            raise ValueError(
                "Invalid URL: hostname is not valid."
            )

        is_ip = 0

    domain_length = len(hostname)
    subdomain_count = max(hostname.count(".") - 1, 0)

    tld = hostname.split(".")[-1] if hostname else ""
    tld_length = len(tld)

    # URL character features
    url_length = len(url)

    # Candidate H: empirically validated against 235,795
    # PhiUSIIL records, with 99.9992% exact agreement.
    cleaned_url = url[:url_length]

    cleaned_url = re.sub(
        r"^https?://",
        "",
        cleaned_url,
        flags=re.IGNORECASE
    )

    cleaned_url = re.sub(
        r"www\.",
        "",
        cleaned_url,
        flags=re.IGNORECASE
    )

    cleaned_url = re.sub(
        r"https?://",
        "",
        cleaned_url,
        flags=re.IGNORECASE
    )

    letters = sum(
        character.isalpha()
        for character in cleaned_url
    )

    # Count digits
    digits = sum(
        c.isdigit() for c in cleaned_url
    )

    # Dataset-compatible special-character count.
    # Excludes ?, = and %.
    special_chars = sum(
        not c.isalnum() and c not in "?=%"
        for c in cleaned_url
    )

    # Separate ratio calculation.
    special_chars_for_ratio = sum(
        not c.isalnum() and c != "%"
        for c in cleaned_url
    )

    # Provisional obfuscation calculation.
    obfuscated_chars = sum(
        c in "%\\" for c in url
    )

    has_obfuscation = int(obfuscated_chars > 0)

    # Build feature dictionary
    features = {
        "URLLength": url_length,
        "DomainLength": domain_length,
        "IsDomainIP": is_ip,
        "TLD": tld,
        "TLDLength": tld_length,
        "NoOfSubDomain": subdomain_count,
        "HasObfuscation": has_obfuscation,
        "NoOfObfuscatedChar": obfuscated_chars,
        "ObfuscationRatio": (
            round(obfuscated_chars / url_length, 3)
            if url_length else 0
        ),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": (
            round(letters / url_length, 3)
            if url_length else 0
        ),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": (
            round(digits / url_length, 3)
            if url_length else 0
        ),
        "NoOfEqualsInURL": url.count("="),
        "NoOfQMarkInURL": url.count("?"),
        "NoOfAmpersandInURL": url.count("%"),
        "NoOfOtherSpecialCharsInURL": special_chars,
        "SpacialCharRatioInURL": (
            round(
                special_chars_for_ratio / url_length,
                3
            )
            if url_length else 0
        ),
        "IsHTTPS": int(parsed.scheme.lower() == "https")
    }

    return features


# Test the extractor
if __name__ == "__main__":

    test_urls = [
        "https://www.google.com",
        "http://192.168.1.1/login",
        "https://secure-login-example.com",
        "https://example.com/login?id=123",
        "https://www.northcm.ac.th",
        "https://www.woolworthsrewards.com.au"
    ]

    for test_url in test_urls:

        print("\n" + "=" * 70)
        print("URL:", test_url)
        print("=" * 70)

        try:
            result = extract_phiusiil_url_features(test_url)

            for feature, value in result.items():
                print(f"{feature:30s}: {value}")

        except ValueError as error:
            print("ERROR:", error)
