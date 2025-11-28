"""
Utility script to transform custom CSV files into the canonical format
expected by the Tourist Reviews pipeline.
"""

import os
import pandas as pd
from datetime import datetime
from pathlib import Path


def normalize_label(label: str) -> str:
    label = str(label).strip().lower()
    if label.startswith("pos"):
        return "positive"
    if label.startswith("neg"):
        return "negative"
    return "neutral"


def slugify(value: str) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("__", "_")
    )


def prepare_datasets(data_dir: Path):
    processed_path = data_dir / "processed_rev.csv"
    ranked_path = data_dir / "ranked_city_sentiment.csv"
    summary_path = data_dir / "city_sentiment_summary.csv"

    if not processed_path.exists():
        raise FileNotFoundError(
            f"Expected file {processed_path} not found. Please ensure your "
            "processed reviews CSV is present."
        )

    print(f"Loading {processed_path} ...")
    df = pd.read_csv(processed_path)
    print(f"Loaded {len(df):,} rows")

    def pick_text(row):
        for col in ("Raw_Review", "Review"):
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    df["review_text"] = df.apply(pick_text, axis=1)
    df = df[df["review_text"].str.strip() != ""]
    df["sentiment"] = df["Predicted_Sentiment"].fillna("neutral").map(normalize_label)

    train_df = df[["review_text", "sentiment"]].copy()
    train_path = data_dir / "train.csv"
    train_df.to_csv(train_path, index=False)
    print(f"Wrote {train_path} with {len(train_df):,} rows")

    # Reviews dataset for recommender
    reviews = pd.DataFrame()
    reviews["user_id"] = df["Name"].fillna("anonymous").apply(
        lambda x: str(x).strip() if str(x).strip() else "anonymous"
    )
    reviews["item_id"] = df["City"].fillna("unknown_city").apply(slugify)
    reviews["text"] = df["review_text"]
    reviews["sentiment"] = df["sentiment"]
    rating_map = {"positive": 5.0, "neutral": 3.0, "negative": 1.5}
    prob_map = {"positive": 0.9, "neutral": 0.5, "negative": 0.1}
    reviews["rating"] = reviews["sentiment"].map(rating_map).fillna(3.0)
    reviews["sentiment_prob_positive"] = reviews["sentiment"].map(prob_map).fillna(0.5)

    created_at = pd.to_datetime(df.get("Date"), errors="coerce")
    created_at = created_at.fillna(pd.Timestamp.utcnow())
    reviews["created_at"] = created_at.dt.strftime("%Y-%m-%dT%H:%M:%S")
    reviews["id"] = [f"rev_{i+1}" for i in range(len(reviews))]
    reviews = reviews[
        ["id", "user_id", "item_id", "text", "rating", "sentiment",
         "sentiment_prob_positive", "created_at"]
    ]

    reviews_path = data_dir / "reviews.csv"
    reviews.to_csv(reviews_path, index=False)
    print(f"Wrote {reviews_path} with {len(reviews):,} rows")

    # Items metadata
    if ranked_path.exists():
        items_source = pd.read_csv(ranked_path)
    elif summary_path.exists():
        items_source = pd.read_csv(summary_path)
    else:
        raise FileNotFoundError(
            "Neither ranked_city_sentiment.csv nor city_sentiment_summary.csv "
            "found. Cannot build items metadata."
        )

    def build_description(row):
        total = row.get("Total_Reviews", 0)
        score = row.get("Sentiment_Score", row.get("Positive_%", 0))
        return (
            f"{row['City']} with {int(total):,} reviews "
            f"(sentiment score {score:.2f})."
        )

    items = pd.DataFrame()
    items["item_id"] = items_source["City"].apply(slugify)
    items["name"] = items_source["City"]
    items["description"] = items_source.apply(build_description, axis=1)
    items["location"] = items_source["City"]

    def build_tags(row):
        tags = []
        for label in ("Positive_%", "Neutral_%", "Negative_%"):
            if label in row:
                tags.append(f"{label.replace('_%', '').lower()}:{row[label]:.1f}%")
        return "|".join(tags)

    items["tags"] = items_source.apply(build_tags, axis=1)
    items_path = data_dir / "items.csv"
    items.to_csv(items_path, index=False)
    print(f"Wrote {items_path} with {len(items):,} rows")


if __name__ == "__main__":
    data_directory = Path("data")
    prepare_datasets(data_directory)

