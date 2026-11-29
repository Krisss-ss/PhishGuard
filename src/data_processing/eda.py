
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. CREATE FOLDER FOR SAVING GRAPHS
# ==========================================

os.makedirs("reports/figures", exist_ok=True)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

uci = pd.read_csv("data/raw/uci_phishing.csv")
phiusiil = pd.read_csv("data/raw/phiusiil.csv")

sns.set_theme(style="whitegrid")

print("========== DATASET INFORMATION ==========")

print("UCI Dataset Shape:", uci.shape)
print("PhiUSIIL Dataset Shape:", phiusiil.shape)


# ==========================================
# 3. TARGET DISTRIBUTION - UCI
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(data=uci, x="Result")

plt.title("UCI Dataset: Target Distribution")
plt.xlabel("Result (-1: Phishing, 1: Legitimate)")
plt.ylabel("Number of Websites")

plt.tight_layout()
plt.savefig("reports/figures/uci_target_distribution.png")
plt.close()


# ==========================================
# 4. TARGET DISTRIBUTION - PHIUSIIL
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(data=phiusiil, x="label")

plt.title("PhiUSIIL Dataset: Target Distribution")
plt.xlabel("Label (0: Phishing, 1: Legitimate)")
plt.ylabel("Number of Websites")

plt.tight_layout()
plt.savefig("reports/figures/phiusiil_target_distribution.png")
plt.close()


# ==========================================
# 5. MISSING VALUE ANALYSIS
# ==========================================

print("\n========== MISSING VALUE ANALYSIS ==========")

uci_missing = uci.isnull().sum()
phiusiil_missing = phiusiil.isnull().sum()

print("\nUCI Total Missing Values:", uci_missing.sum())
print("PhiUSIIL Total Missing Values:", phiusiil_missing.sum())


# ==========================================
# 6. FUNCTION TO PLOT MISSING VALUES
# ==========================================


def plot_missing_values(df, dataset_name, filename):

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    plt.figure(figsize=(10, 5))

    if missing.empty:
        plt.text(
            0.5, 0.5,
            "No Missing Values Found",
            ha="center",
            va="center",
            fontsize=16
        )
        plt.xticks([])
        plt.yticks([])
    else:
        missing.plot(kind="bar")
        plt.ylabel("Missing Value Count")
        plt.xticks(rotation=45, ha="right")

    plt.title(f"Missing Values in {dataset_name}")
    plt.tight_layout()
    plt.savefig(f"reports/figures/{filename}")
    plt.close()



# Generate missing value graphs

plot_missing_values(
    uci,
    "UCI Dataset",
    "uci_missing_values.png"
)

plot_missing_values(
    phiusiil,
    "PhiUSIIL Dataset",
    "phiusiil_missing_values.png"
)


# ==========================================
# 7. FINAL MESSAGE
# ==========================================

print("\n========== EDA COMPLETED ==========")

print("All graphs saved successfully!")

print("\nLocation: reports/figures/")



