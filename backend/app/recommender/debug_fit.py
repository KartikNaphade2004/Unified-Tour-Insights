"""
Debug script to test HybridRecommender.fit with current CSV data.
"""

import pandas as pd

from app.recommender.hybrid_recommender import HybridRecommender


def main():
    # Paths are relative to the backend directory when run as a module
    ITEMS_DB = "../data/items.csv"
    REVIEWS_DB = "../data/reviews.csv"

    print("Loading items and reviews...")
    items_df = pd.read_csv(ITEMS_DB)
    reviews_df = pd.read_csv(REVIEWS_DB)
    print(f"items: {len(items_df)}, reviews: {len(reviews_df)}")

    rec = HybridRecommender()
    print("Fitting recommender...")
    rec.fit(
        items_df=items_df,
        reviews_df=reviews_df,
        item_id_col="item_id",
        user_id_col="user_id",
        sentiment_col="sentiment_prob_positive",
        item_description_col="description",
    )
    print("Fit OK")

    print("Generating sample recommendations...")
    recs = rec.recommend(user_id=None, user_profile=None, top_k=5, explain=True)
    for r in recs:
        print(r)


if __name__ == "__main__":
    main()

{
  "cells": [],
  "metadata": {
    "language_info": {
      "name": "python"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 2
}