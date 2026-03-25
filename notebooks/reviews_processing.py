import pandas as pd
import numpy as np

print("=== REVIEWS FEATURE ENGINEERING ===")

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
reviews = pd.read_csv("data/reviews_data.csv")

print("Original Reviews Shape:", reviews.shape)

# -----------------------------
# 2️⃣ Check Unique Products
# -----------------------------
unique_products = reviews["product_id"].unique()
print("Total Unique Products in Reviews:", len(unique_products))

# -----------------------------
# 3️⃣ Smart Sampling (Safe)
# -----------------------------
# Sample up to 100 products (or fewer if dataset smaller)
sample_size = min(100, len(unique_products))

sampled_products = np.random.choice(unique_products, size=sample_size, replace=False)

reviews = reviews[reviews["product_id"].isin(sampled_products)]

print("Filtered Reviews Shape:", reviews.shape)

# -----------------------------
# 4️⃣ Convert Sentiment to Numeric
# -----------------------------
reviews["sentiment_score"] = reviews["sentiment"].map({
    "Positive": 1,
    "Negative": -1,
    "Neutral": 0
})

# Fill any missing mapping (just in case)
reviews["sentiment_score"] = reviews["sentiment_score"].fillna(0)

# -----------------------------
# 5️⃣ Aggregate Per Product
# -----------------------------
reviews_grouped = reviews.groupby("product_id").agg({
    "rating": "mean",
    "sentiment_score": "mean",
    "review_text": "count"
}).reset_index()

reviews_grouped.rename(columns={
    "rating": "avg_rating",
    "sentiment_score": "avg_sentiment",
    "review_text": "review_count"
}, inplace=True)

print("\nAggregated Review Features:")
print(reviews_grouped.head())

# -----------------------------
# 6️⃣ Create Review Risk Label
# -----------------------------
low_rating_threshold = reviews_grouped["avg_rating"].quantile(0.25)
negative_sentiment_threshold = reviews_grouped["avg_sentiment"].quantile(0.25)

def assign_review_risk(row):
    if (
        row["avg_rating"] < low_rating_threshold and
        row["avg_sentiment"] < negative_sentiment_threshold
    ):
        return "High"
    elif row["avg_rating"] < low_rating_threshold:
        return "Medium"
    else:
        return "Low"

reviews_grouped["review_risk"] = reviews_grouped.apply(assign_review_risk, axis=1)

# -----------------------------
# 7️⃣ Display Risk Distribution
# -----------------------------
print("\nReview Risk Distribution:")
print(reviews_grouped["review_risk"].value_counts())

# -----------------------------
# 8️⃣ Save Processed File
# -----------------------------
reviews_grouped.to_csv("data/reviews_processed.csv", index=False)

print("\nProcessed review data saved as 'reviews_processed.csv'")