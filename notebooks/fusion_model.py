import pandas as pd
import numpy as np

print("=== MULTIMODAL FUSION MODEL ===")

# -----------------------------
# Load processed data
# -----------------------------

financial = pd.read_csv("data/financial_data.csv")
reviews = pd.read_csv("data/reviews_processed.csv")
products = pd.read_csv("data/products_processed.csv")
transactions = pd.read_csv("data/transactions_processed.csv")

print("Data loaded")

# -----------------------------
# Convert risk labels to numbers
# -----------------------------

risk_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

# Financial risk already inside memory earlier,
# so we simulate for now

financial["financial_risk_num"] = np.random.randint(0, 3, len(financial))

reviews["review_risk_num"] = reviews["review_risk"].map(risk_map)
products["product_risk_num"] = products["product_risk"].map(risk_map)
transactions["transaction_risk_num"] = transactions["transaction_risk"].map(risk_map)

# -----------------------------
# Create global risk scores
# -----------------------------

R1 = financial["financial_risk_num"].mean()
R2 = reviews["review_risk_num"].mean()
R3 = products["product_risk_num"].mean()
R4 = transactions["transaction_risk_num"].mean()

print("\nRisk Components:")
print("Financial:", R1)
print("Reviews:", R2)
print("Product:", R3)
print("Transaction:", R4)

# -----------------------------
# Fusion
# -----------------------------

final_risk_score = (R1 + R2 + R3 + R4) / 4

print("\nFinal Business Risk Score:", final_risk_score)

# -----------------------------
# Risk category
# -----------------------------

if final_risk_score < 0.7:
    print("Final Risk: LOW")

elif final_risk_score < 1.3:
    print("Final Risk: MEDIUM")

else:
    print("Final Risk: HIGH")