"""PhishGuard - Analytics Dashboard."""

import os
import sys
from urllib.parse import urlparse

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

STORAGE_PATH = os.path.join(PROJECT_ROOT, "src", "storage")
sys.path.insert(0, STORAGE_PATH)

from prediction_history import get_prediction_history


st.set_page_config(
    page_title="PhishGuard - Analytics",
    page_icon="��",
    layout="wide"
)

st.title("📈 PhishGuard Analytics Dashboard")
st.write("Monitor phishing detection activity and prediction trends.")

records = get_prediction_history(limit=500)

if not records:
    st.info(
        "No prediction data available yet. "
        "Go to URL Scanner and analyse some URLs first."
    )
    st.stop()

df = pd.DataFrame(records)

# Convert timestamps to Indian Standard Time.
df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
).dt.tz_convert("Asia/Kolkata")

# Prediction labels.
df["prediction_label"] = df["prediction"].map({
    0: "Legitimate",
    1: "Phishing"
})

# Convert probabilities to percentages.
df["phishing_probability"] = (
    df["phishing_probability"] * 100
)

df["legitimate_probability"] = (
    df["legitimate_probability"] * 100
)

# Extract domain names.
def extract_domain(url):
    try:
        return urlparse(
            url if "://" in url else "https://" + url
        ).netloc.lower().removeprefix("www.")
    except Exception:
        return "Unknown"


df["domain"] = df["url"].apply(extract_domain)
df["date"] = df["timestamp"].dt.date

# Key metrics.
total_scans = len(df)
phishing_count = int((df["prediction"] == 1).sum())
legitimate_count = int((df["prediction"] == 0).sum())

phishing_rate = (
    phishing_count / total_scans * 100
    if total_scans else 0
)

unique_domains = df["domain"].nunique()

st.subheader("Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total URLs Scanned", total_scans)
col2.metric("Potential Phishing", phishing_count)
col3.metric("Predicted Legitimate", legitimate_count)
col4.metric("Phishing Detection Rate", f"{phishing_rate:.2f}%")

st.metric("Unique Domains Analysed", unique_domains)

st.divider()

# Prediction distribution.
st.subheader("Prediction Distribution")

distribution = pd.DataFrame({
    "Prediction": ["Legitimate", "Phishing"],
    "Count": [legitimate_count, phishing_count]
})

left, right = st.columns(2)

with left:
    fig_pie = px.pie(
        distribution,
        names="Prediction",
        values="Count",
        title="Legitimate vs Phishing",
        hole=0.4
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with right:
    fig_bar = px.bar(
        distribution,
        x="Prediction",
        y="Count",
        color="Prediction",
        title="Prediction Counts",
        text="Count"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# Daily scanning activity.
st.subheader("Scanning Activity Over Time")

daily_scans = (
    df.groupby("date")
    .size()
    .reset_index(name="Total Scans")
)

fig_daily = px.line(
    daily_scans,
    x="date",
    y="Total Scans",
    markers=True,
    title="Daily URL Scans"
)

st.plotly_chart(fig_daily, use_container_width=True)

# Daily phishing and legitimate predictions.
daily_predictions = (
    df.groupby(["date", "prediction_label"])
    .size()
    .reset_index(name="Count")
)

fig_daily_predictions = px.bar(
    daily_predictions,
    x="date",
    y="Count",
    color="prediction_label",
    barmode="stack",
    title="Daily Prediction Breakdown"
)

st.plotly_chart(
    fig_daily_predictions,
    use_container_width=True
)

st.divider()

# Frequently analysed domains.
st.subheader("Most Frequently Analysed Domains")

top_domains = (
    df.groupby("domain")
    .size()
    .reset_index(name="Scans")
    .sort_values("Scans", ascending=False)
    .head(10)
)

if not top_domains.empty:
    fig_domains = px.bar(
        top_domains.sort_values("Scans"),
        x="Scans",
        y="domain",
        orientation="h",
        title="Top 10 Analysed Domains"
    )
    st.plotly_chart(fig_domains, use_container_width=True)

st.divider()

# Recent predictions.
st.subheader("Recent Predictions")

recent_df = df.sort_values(
    "timestamp", ascending=False
).head(10)

recent_display = recent_df[
    [
        "timestamp",
        "url",
        "prediction_label",
        "phishing_probability",
        "legitimate_probability"
    ]
].rename(columns={
    "timestamp": "Scan Time (IST)",
    "url": "URL",
    "prediction_label": "Prediction",
    "phishing_probability": "Phishing Probability (%)",
    "legitimate_probability": "Legitimate Probability (%)"
})

st.dataframe(
    recent_display,
    use_container_width=True,
    hide_index=True
)

# CSV export.
csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Analytics Data (CSV)",
    data=csv_data,
    file_name="phishguard_analytics.csv",
    mime="text/csv"
)

st.caption(
    "Analytics are based on the latest 500 saved predictions. "
    "PhishGuard is an experimental phishing detection prototype."
)
