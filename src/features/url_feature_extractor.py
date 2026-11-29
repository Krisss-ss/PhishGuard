
import re
import ipaddress
from urllib.parse import urlparse

import tldextract


def extract_url_features(url):
    """
    Extract URL-based features for PhishGuard.

    Returns a dictionary of URL characteristics.
    """

    # Add a scheme if the user has not provided one
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url

    parsed = urlparse(url)
    hostname = parsed.hostname or ""

    if not hostname:
        raise ValueError("Invalid URL: hostname not found")

    # Extract domain information
    extracted = tldextract.extract(hostname)

    # Check whether hostname is an IP address
    try:
        ipaddress.ip_address(hostname)
        is_ip = 1
    except ValueError:
        is_ip = -1

    # URL features
    features = {
        "having_ip_address": is_ip,
        "url_length": len(url),
        "shortining_service": (
            1 if any(x in hostname.lower() for x in [
                "bit.ly", "tinyurl.com", "t.co",
                "goo.gl", "is.gd", "ow.ly"
            ]) else -1
        ),
        "having_at_symbol": 1 if "@" in url else -1,
        "double_slash_redirecting": (
            1 if url.find("//", 7) != -1 else -1
        ),
        "prefix_suffix": 1 if "-" in hostname else -1,
        "having_sub_domain": (
            1 if len(extracted.subdomain.split(".")) >= 2
            else -1
        ),
        "port": 1 if parsed.port else -1,
        "https_token": (
            1 if "https" in hostname.lower() else -1
        )
    }

    return features


if __name__ == "__main__":

    test_urls = [
        "https://www.google.com",
        "http://192.168.1.1/login",
        "https://secure-login-example.com"
    ]

    for url in test_urls:
        print("\nURL:", url)
        print(extract_url_features(url))
