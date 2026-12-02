"""PhishGuard - Phishing Website Detection System."""

import os
import sys

import joblib
import pandas as pd
import streamlit as st

# Allow imports from the src/features directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PATH = os.path.join(PROJECT_ROOT, "src", "features")
STORAGE_PATH = os.path.join(PROJECT_ROOT, "src", "storage")
sys.path.insert(0, STORAGE_PATH)

from prediction_history import initialize_database, save_prediction

initialize_database()
MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "phishguard_url_logistic_regression_threshold_040.joblib"
)

sys.path.insert(0, FEATURES_PATH)

from phiusiil_url_extractor import extract_phiusiil_url_features


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="PhishGuard",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ PhishGuard")
st.subheader("Phishing Website Detection System")

st.write(
    "Enter a website URL to analyse its URL-based characteristics "
    "and predict whether it is potentially phishing or legitimate."
)

st.warning(
    "Experimental prototype: some URL feature-extraction formulas "
    "are still being validated. Do not use this result as the sole "
    "basis for deciding whether a website is safe."
)


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    saved_model = joblib.load(MODEL_PATH)

    model = saved_model["pipeline"]
    threshold = saved_model["threshold"]

    return model, threshold


try:
    model, threshold = load_model()
except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()


# --------------------------------------------------
# URL input
# --------------------------------------------------

st.markdown("### 🔍 Analyse a website")

with st.form("url_analysis_form"):
    entered_url = st.text_input(
        "Website URL",
        placeholder="https://example.com"
    )

    analyse_button = st.form_submit_button(
        "Analyse URL",
        use_container_width=True
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if analyse_button:

    if not entered_url.strip():
        st.error("Please enter a website URL.")

    else:
        try:
            with st.spinner("Analysing URL..."):

                # Extract URL features.
                extracted_features = extract_phiusiil_url_features(
                    entered_url
                )

                # Use the exact feature order expected by the model.
                expected_features = list(model.feature_names_in_)

                feature_data = {
                    feature: extracted_features[feature]
                    for feature in expected_features
                }

                input_df = pd.DataFrame([feature_data])

                # Generate phishing probability.
                probabilities = model.predict_proba(input_df)[0]
                # Get probability corresponding to phishing class (1).
                model_classes = list(model.classes_)
                phishing_index = model_classes.index(1)
                phishing_probability = probabilities[phishing_index]
                legitimate_probability = 1 - phishing_probability
                # Apply the validation-selected threshold.
                prediction = int(phishing_probability >= threshold)
                # Save the successful prediction to SQLite.
                record_id = save_prediction(
                   url=entered_url,
                   prediction=prediction,
                   phishing_probability=phishing_probability,
                   legitimate_probability=legitimate_probability,
                   threshold=threshold
                   )


            st.divider()
            st.markdown("### 📊 Analysis Result")

            st.write(f"**Analysed URL:** `{entered_url}`")

            if prediction == 1:

                st.error("⚠️ Potential Phishing Website")

                st.metric(
                    "Phishing probability",
                    f"{phishing_probability * 100:.2f}%"
                )

                st.write(
                    "The model classified this URL as potentially "
                    "phishing. Avoid entering passwords or sensitive "
                    "information unless the website is independently verified."
                )

            else:

                st.success("✅ Predicted Legitimate Website")

                st.metric(
                    "Legitimate probability",
                    f"{legitimate_probability * 100:.2f}%"
                )

                st.write(
                    "The model classified this URL as legitimate. "
                    "This does not guarantee that the website is safe."
                )

            # Show both probabilities.
            st.markdown("#### Prediction probabilities")

            probability_df = pd.DataFrame({
                "Category": ["Legitimate", "Phishing"],
                "Probability": [
                    legitimate_probability,
                    phishing_probability
                ]
            })

            st.bar_chart(
                probability_df.set_index("Category")
            )
            st.caption(
                f"Classification threshold: {threshold:.2f}"

            )
            # Show extracted features.
            with st.expander("View extracted URL features"):

                feature_display = pd.DataFrame({
                    "Feature": list(extracted_features.keys()),
                    "Value": list(extracted_features.values())
                })

                st.dataframe(
                    feature_display,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as error:
            st.error(f"Unable to analyse this URL: {error}")


# --------------------------------------------------
# Project information
# --------------------------------------------------

st.divider()

st.markdown("### About PhishGuard")

st.write(
    "PhishGuard is a machine-learning project that investigates "
    "phishing website detection using URL-based features from the "
    "PhiUSIIL dataset."
)

st.caption(
    "Model: Logistic Regression | Dataset: PhiUSIIL | "
    "Output classes: 0 = Legitimate, 1 = Phishing"
)
