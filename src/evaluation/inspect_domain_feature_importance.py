
import pandas as pd
import joblib

# Load the trained domain-level Decision Tree
model = joblib.load(
    "models/phiusiil_domain_full_decisiontree.joblib"
)

# Get the fitted preprocessing component
preprocessor = model.named_steps["preprocessor"]

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Get Decision Tree feature importance
importances = model.named_steps["classifier"].feature_importances_

# Create a DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n" + "=" * 60)
print("TOP 20 MOST IMPORTANT FEATURES")
print("=" * 60)

print(importance_df.head(20).to_string(index=False))

# Save complete feature importance
importance_df.to_csv(
    "reports/domain_feature_importance.csv",
    index=False
)

print("\nComplete feature importance saved to:")
print("reports/domain_feature_importance.csv")
