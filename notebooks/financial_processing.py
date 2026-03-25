import pandas as pd
import numpy as np

print("=== FINANCIAL FEATURE ENGINEERING ===")

# Load financial data
financial = pd.read_csv("data/financial_data.csv")

# Identify sales columns
sales_columns = [col for col in financial.columns if "sales_month" in col]

# 1. Total Sales
financial["total_sales"] = financial[sales_columns].sum(axis=1)

# 2. Average Monthly Sales
financial["avg_monthly_sales"] = financial[sales_columns].mean(axis=1)

# 3. Sales Volatility (Standard Deviation)
financial["sales_volatility"] = financial[sales_columns].std(axis=1)

# 4. Growth Rate (Month 12 - Month 1)
financial["growth"] = financial["sales_month_12"] - financial["sales_month_1"]

# 5. Normalized Growth
financial["normalized_growth"] = financial["growth"] / (financial["sales_month_1"] + 1)

# 6. Revenue Estimate
financial["estimated_revenue"] = financial["price"] * financial["total_sales"]

print("\nNew Features Created Successfully")

print("\nSample of New Features:")
print(financial[[
    "product_id",
    "total_sales",
    "avg_monthly_sales",
    "sales_volatility",
    "growth",
    "normalized_growth",
    "estimated_revenue"
]].head())

# -----------------------------
# CREATE FINANCIAL RISK LABEL
# -----------------------------

print("\nCreating Financial Risk Label...")

# Define thresholds
low_sales_threshold = financial["avg_monthly_sales"].quantile(0.25)
high_volatility_threshold = financial["sales_volatility"].quantile(0.75)

def assign_financial_risk(row):
    if (
        row["growth"] < 0 and
        row["sales_volatility"] > high_volatility_threshold and
        row["avg_monthly_sales"] < low_sales_threshold
    ):
        return "High"
    elif row["growth"] < 0:
        return "Medium"
    else:
        return "Low"

financial["financial_risk"] = financial.apply(assign_financial_risk, axis=1)

print("Financial Risk Label Created Successfully")

print("\nRisk Distribution:")
print(financial["financial_risk"].value_counts())