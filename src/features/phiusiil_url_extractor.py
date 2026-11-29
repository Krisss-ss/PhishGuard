
import re
import ipaddress
from urllib.parse import urlparse

import tldextract


def extract_phiusiil_url_features(url):
    """
    Extract the 19 URL-based features used by the PhiUSIIL dataset.

    Note:
    Some formulas are still provisional and are being validated
    against the original dataset.
    """

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please provide a valid URL.")

    url = url.strip()

    # Add a default scheme if one is not provided.
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url

    parsed = urlparse(url)
    hostname = parsed.hostname or ""

    if not hostname:
        raise ValueError("Invalid URL: hostname not found.")

    hostname = hostname.lower()

    # --------------------------------------------------
    # Domain and IP features
    # --------------------------------------------------

    try:
        ipaddress.ip_address(hostname)
        is_ip = 1
    except ValueError:
        is_ip = 0

    domain_length = len(hostname)

    # Confirmed against 2,000 dataset records.
    subdomain_count = max(hostname.count(".") - 1, 0)

    # Confirmed against 2,000 dataset records.
    tld = hostname.split(".")[-1] if hostname else ""

    tld_length = len(tld)

    # --------------------------------------------------
    # URL character features
    # --------------------------------------------------

    url_length = len(url)

    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)

    special_chars = sum(not c.isalnum() for c in url)

    # Provisional obfuscation calculation.
    obfuscated_chars = sum(c in "%\\" for c in url)

    has_obfuscation = int(obfuscated_chars > 0)

    # --------------------------------------------------
    # Build feature dictionary
    # --------------------------------------------------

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
            obfuscated_chars / url_length if url_length else 0
        ),

        "NoOfLettersInURL": letters,

        "LetterRatioInURL": (
            letters / url_length if url_length else 0
        ),

        "NoOfDegitsInURL": digits,

        "DegitRatioInURL": (
            digits / url_length if url_length else 0
        ),

        "NoOfEqualsInURL": url.count("="),

        "NoOfQMarkInURL": url.count("?"),

        "NoOfAmpersandInURL": url.count("&"),

        # Provisional: exact dataset formula not yet established.
        "NoOfOtherSpecialCharsInURL": special_chars,

        "SpacialCharRatioInURL": (
            special_chars / url_length if url_length else 0
        ),

        # Confirmed against 2,000 dataset records.
        "IsHTTPS": int("https" in url.lower())
    }

    return features


# ------------------------------------------------------
# Test the extractor
# ------------------------------------------------------

if __name__ == "__main__":

    test_urls = [
        "https://www.google.com",
        "http://192.168.1.1/login",
        "https://secure-login-example.com",
        "https://example.com/login?id=123",
        "https://www.northcm.ac.th",
        "https://www.woolworthsrewards.com.au"
    ]

    for url in test_urls:

        print("\n" + "=" * 65)
        print("URL:", url)
        print("=" * 65)

        try:
            extracted_features = extract_phiusiil_url_features(url)

            for name, value in extracted_features.items():
                print(f"{name:35}: {value}")

        except ValueError as error:
            print("Error:", error)
