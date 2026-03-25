import shap
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

print("=== EXPLAINABLE AI ===")

# Example risk components dataset

data = pd.DataFrame({
    "financial": np.random.rand(100),
    "reviews": np.random.rand(100),
    "product": np.random.rand(100),
    "transaction": np.random.rand(100)
})

# target = final risk
data["final"] = (
    data["financial"]
    + data["reviews"]
    + data["product"]
    + data["transaction"]
) / 4


X = data[["financial", "reviews", "product", "transaction"]]
y = data["final"]

model = RandomForestRegressor()
model.fit(X, y)

explainer = shap.Explainer(model, X)
shap_values = explainer(X)

print("SHAP values calculated")

shap.plots.bar(shap_values)