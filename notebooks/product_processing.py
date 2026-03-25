import pandas as pd
import numpy as np

print("=== PRODUCT / COUNTERFEIT RISK ENGINEERING ===")

# Load products dataset
products = pd.read_csv("data/images/counterfeit_products.csv")

print("Products Shape:", products.shape)

# -----------------------------
# 1️⃣ Create Risk Indicators
# -----------------------------

# Seller reliability score
products["seller_risk_score"] = (
    (5 - products["seller_rating"]) * 2 +
    products["spelling_errors"] * 1.5 +
    products["unusual_payment_patterns"] * 2 +
    products["ip_location_mismatch"] * 2
)

# Normalize seller risk
products["seller_risk_score"] = (
    products["seller_risk_score"] /
    products["seller_risk_score"].max()
)

# -----------------------------
# 2️⃣ Create Counterfeit Risk Label
# -----------------------------

def assign_product_risk(row):
    if row["is_counterfeit"] == True:
        return "High"
    elif row["seller_risk_score"] > 0.6:
        return "Medium"
    else:
        return "Low"

products["product_risk"] = products.apply(assign_product_risk, axis=1)

print("\nProduct Risk Distribution:")
print(products["product_risk"].value_counts())

# -----------------------------
# 3️⃣ Save Processed Data
# -----------------------------

products.to_csv("data/products_processed.csv", index=False)

print("\nProcessed product data saved as 'products_processed.csv'")