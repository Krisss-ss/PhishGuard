import joblib
import pandas as pd

# Load saved model
model = joblib.load(
    "models/phishguard_url_logistic_regression.joblib"
)

# Load a few unseen test records
X_test = pd.read_csv(
    "data/processed/phiusiil_domain_url_X_test.csv"
)

y_test = pd.read_csv(
    "data/processed/phiusiil_domain_test_y.csv"
).squeeze("columns")

# Select five test records
sample = X_test.head(5)
actual = y_test.head(5)

# Generate predictions
predictions = model.predict(sample)
probabilities = model.predict_proba(sample)

print("\nSAVED MODEL TEST")
print("=" * 45)

for i in range(len(sample)):

    result = (
        "PHISHING" if predictions[i] == 1
        else "LEGITIMATE"
    )

    print(f"\nWebsite {i + 1}")
    print("Actual:", "PHISHING" if actual.iloc[i] == 1 else "LEGITIMATE")
    print("Predicted:", result)
    print("Phishing probability:", round(probabilities[i][1] * 100, 2), "%")

print("\nSaved model loaded and tested successfully!")