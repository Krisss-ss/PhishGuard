"""SQLite storage for PhishGuard prediction history."""

import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "data" / "phishguard.db"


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
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                url TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                phishing_probability REAL NOT NULL,
                legitimate_probability REAL NOT NULL,
                threshold REAL NOT NULL
            )
        """)


def save_prediction(
    url,
    prediction,
    phishing_probability,
    legitimate_probability,
    threshold
):
    initialize_database()

    stored_url = sanitize_url(url)
    timestamp = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO prediction_history (
                timestamp,
                url,
                prediction,
                phishing_probability,
                legitimate_probability,
                threshold
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            stored_url,
            int(prediction),
            float(phishing_probability),
            float(legitimate_probability),
            float(threshold)
        ))

        return cursor.lastrowid


def get_prediction_history(limit=500):
    initialize_database()

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                id,
                timestamp,
                url,
                prediction,
                phishing_probability,
                legitimate_probability,
                threshold
            FROM prediction_history
            ORDER BY id DESC
            LIMIT ?
        """, (int(limit),)).fetchall()

    return [dict(row) for row in rows]
