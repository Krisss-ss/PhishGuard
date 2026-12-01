"""Tests for URL feature extraction."""

import pytest

from src.features.url_feature_extractor import extract_url_features
from src.features.phiusiil_url_extractor import extract_phiusiil_url_features


def test_phiusiil_extractor_returns_dictionary():
    result = extract_phiusiil_url_features("https://www.google.com")

    assert isinstance(result, dict)
    assert result["IsHTTPS"] == 1
    assert result["TLD"] == "com"


def test_phiusiil_extractor_rejects_empty_url():
    with pytest.raises(ValueError):
        extract_phiusiil_url_features("")


def test_phiusiil_extractor_rejects_invalid_url():
    with pytest.raises(ValueError):
        extract_phiusiil_url_features("not a valid url")


def test_uci_extractor_returns_dictionary():
    result = extract_url_features("https://www.google.com")

    assert isinstance(result, dict)
    assert len(result) > 0


def test_uci_extractor_rejects_empty_url():
    with pytest.raises(ValueError):
        extract_url_features("")