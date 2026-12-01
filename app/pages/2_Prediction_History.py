"""PhishGuard - Prediction History Dashboard."""

import os
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

STORAGE_PATH = os.path.join(PROJECT_ROOT, "src", "storage")
sys.path.insert(0, STORAGE_PATH)

from prediction_history import get_prediction_history


st.set_page_config(
    page_title="PhishGuard - Prediction History",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Prediction History")
st.write("Review previous URL analyses performed by PhishGuard.")

records = get_prediction_history(limit=500)

if not records:
    st.info(
        "No predictions have been saved yet. "
        "Go to URL Scanner and analyse a website first."
    )
    st.stop()

df = pd.DataFrame(records)

# Convert timestamps to readable local time.
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
).dt.tz_convert("Asia/Kolkata")

df["prediction_label"] = df["prediction"].map({
    0: "Legitimate",
    1: "Phishing"
})

df["phishing_probability"] = (
    df["phishing_probability"] * 100
)

df["legitimate_probability"] = (
    df["legitimate_probability"] * 100
)

# Dashboard metrics.
total_scans = len(df)
phishing_count = int((df["prediction"] == 1).sum())
legitimate_count = int((df["prediction"] == 0).sum())

col1, col2, col3 = st.columns(3)

col1.metric("Total URLs Scanned", total_scans)
col2.metric("Potential Phishing", phishing_count)
col3.metric("Predicted Legitimate", legitimate_count)

st.divider()

# Prediction distribution.
st.subheader("Prediction Distribution")

chart_data = pd.DataFrame({
    "Category": ["Legitimate", "Phishing"],
    "Count": [legitimate_count, phishing_count]
})

st.bar_chart(
    chart_data.set_index("Category")
)

st.divider()

# Search and filter.
st.subheader("Previous Scans")

search_text = st.text_input(
    "Search by URL",
    placeholder="Enter a domain or URL..."
)

filter_choice = st.selectbox(
    "Filter predictions",
    ["All", "Phishing", "Legitimate"]
)

filtered_df = df.copy()

if search_text.strip():
    filtered_df = filtered_df[
        filtered_df["url"].str.contains(
            search_text,
            case=False,
            na=False,
            regex=False
        )
    ]

if filter_choice == "Phishing":
    filtered_df = filtered_df[
        filtered_df["prediction"] == 1
    ]

elif filter_choice == "Legitimate":
    filtered_df = filtered_df[
        filtered_df["prediction"] == 0
    ]

display_df = filtered_df.rename(columns={
    "id": "ID",
    "timestamp": "Scan Time (IST)",
    "url": "URL",
    "prediction_label": "Prediction",
    "phishing_probability": "Phishing Probability (%)",
    "legitimate_probability": "Legitimate Probability (%)",
    "threshold": "Threshold"
})

display_columns = [
    "ID",
    "Scan Time (IST)",
    "URL",
    "Prediction",
    "Phishing Probability (%)",
    "Legitimate Probability (%)",
    "Threshold"
]

st.dataframe(
    display_df[display_columns],
    use_container_width=True,
    hide_index=True
)

st.caption(
    f"Showing {len(filtered_df)} of {total_scans} saved predictions. "
    "The database query is limited to the latest 500 records."
)

# CSV export.
csv_data = display_df[display_columns].to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Prediction History (CSV)",
    data=csv_data,
    file_name="phishguard_prediction_history.csv",
    mime="text/csv"
)