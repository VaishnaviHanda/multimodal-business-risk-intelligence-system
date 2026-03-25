import pandas as pd
import numpy as np

print("=== TRANSACTION RISK ENGINEERING ===")

# Load dataset
transactions = pd.read_csv("data/images/counterfeit_transactions.csv")

print("Transactions Shape:", transactions.shape)

# -----------------------------
# 1️⃣ Create Risk Score
# -----------------------------

transactions["transaction_risk_score"] = (
    transactions["velocity_flag"] * 2 +
    transactions["geolocation_mismatch"] * 2 +
    transactions["refund_requested"] * 1.5 +
    transactions["device_fingerprint_new"] * 1.5 +
    transactions["discount_percentage"] / 50 +
    transactions["delivery_time_days"] / 10
)

# Normalize
transactions["transaction_risk_score"] = (
    transactions["transaction_risk_score"] /
    transactions["transaction_risk_score"].max()
)

# -----------------------------
# 2️⃣ Create Risk Label
# -----------------------------

def assign_transaction_risk(row):
    if row["involves_counterfeit"] == True:
        return "High"
    elif row["transaction_risk_score"] > 0.6:
        return "Medium"
    else:
        return "Low"

transactions["transaction_risk"] = transactions.apply(
    assign_transaction_risk,
    axis=1
)

print("\nTransaction Risk Distribution:")
print(transactions["transaction_risk"].value_counts())

# -----------------------------
# 3️⃣ Save
# -----------------------------

transactions.to_csv(
    "data/transactions_processed.csv",
    index=False
)

print("\nProcessed transaction data saved")