
"""Supabase PostgreSQL storage for PhishGuard prediction history."""

import streamlit as st
from supabase import create_client
from urllib.parse import urlsplit, urlunsplit


_supabase_client = None


def sanitize_url(url):
    """
    Remove credentials, query parameters and fragments before storage.
    The original URL is still used for the current prediction.
    """
    parsed = urlsplit(url.strip())

    hostname = parsed.hostname or ""

    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"

    if parsed.port:
        hostname = f"{hostname}:{parsed.port}"

    return urlunsplit((
        parsed.scheme,
        hostname,
        parsed.path,
        "",
        ""
    ))


def get_connection():
    """Return a cached Supabase client."""
    global _supabase_client

    if _supabase_client is None:
        supabase_url = st.secrets["SUPABASE_URL"]
        supabase_key = st.secrets["SUPABASE_SECRET_KEY"]

        _supabase_client = create_client(
            supabase_url,
            supabase_key
        )

    return _supabase_client


def initialize_database():
    """
    Verify that the Supabase table is accessible.
    The table is created separately in Supabase.
    """
    client = get_connection()

    client.table("prediction_history").select(
        "id"
    ).limit(1).execute()


def save_prediction(
    url,
    prediction,
    phishing_probability,
    legitimate_probability,
    threshold
):
    """Save a prediction to Supabase."""

    client = get_connection()

    record = {
        "url": sanitize_url(url),
        "prediction": int(prediction),
        "phishing_probability": float(phishing_probability),
        "legitimate_probability": float(legitimate_probability),
        "threshold": float(threshold)
    }

    response = (
        client.table("prediction_history")
        .insert(record)
        .execute()
    )

    if not response.data:
        raise RuntimeError("Supabase did not return the inserted record.")

    return response.data[0]["id"]


def get_prediction_history(limit=500):
    """Retrieve the latest prediction records."""

    client = get_connection()

    limit = max(1, min(int(limit), 5000))

    response = (
        client.table("prediction_history")
        .select(
            "id, timestamp, url, prediction, "
            "phishing_probability, legitimate_probability, threshold"
        )
        .order("id", desc=True)
        .limit(limit)
        .execute()
    )

    return response.data or []
