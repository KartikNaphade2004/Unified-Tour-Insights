"""
Recommendation API endpoints.
"""

from fastapi import APIRouter, HTTPException, Query
from app.api.schemas import RecommendationRequest, RecommendationResponse, RecommendationItem
from app.recommender.hybrid_recommender import HybridRecommender
import pandas as pd
import os

router = APIRouter(prefix="/api", tags=["recommendations"])

# Global recommender
recommender: HybridRecommender = None

# Paths are relative to the backend directory
ITEMS_DB = "../data/items.csv"
REVIEWS_DB = "../data/reviews.csv"


def get_recommender() -> HybridRecommender:
    """Get or initialize recommender."""
    global recommender
    if recommender is None:
        # Try to load existing recommender
        recommender_path = "models/recommender.pkl"
        if os.path.exists(recommender_path):
            try:
                recommender = HybridRecommender.load(recommender_path)
                return recommender
            except Exception as e:
                print(f"Could not load recommender: {e}")
        
        # Initialize new recommender
        if os.path.exists(ITEMS_DB) and os.path.exists(REVIEWS_DB):
            items_df = pd.read_csv(ITEMS_DB)
            reviews_df = pd.read_csv(REVIEWS_DB)
            
            # Ensure required columns exist
            if 'sentiment_prob_positive' not in reviews_df.columns:
                # Compute from sentiment column
                reviews_df['sentiment_prob_positive'] = reviews_df['sentiment'].apply(
                    lambda x: 1.0 if x == 'positive' else 0.0 if x == 'negative' else 0.5
                )
            
            recommender = HybridRecommender()
            recommender.fit(
                items_df=items_df,
                reviews_df=reviews_df,
                item_id_col='item_id',
                user_id_col='user_id',
                sentiment_col='sentiment_prob_positive',
                item_description_col='description'
            )
            recommender.save(recommender_path)
        else:
            raise HTTPException(
                status_code=500,
                detail="Items and reviews data not found. Please ensure data files exist."
            )
    
    return recommender


@router.get("/recommendations", response_model=RecommendationResponse)
async def get_recommendations(
    user_id: str = Query(None, description="User ID"),
    top_k: int = Query(10, ge=1, le=100, description="Number of recommendations")
):
    """
    Get personalized recommendations.
    """
    try:
        rec = get_recommender()
        
        # Get user profile (liked items) if user_id provided
        user_profile = None
        if user_id:
            reviews_df = pd.read_csv(REVIEWS_DB)
            user_reviews = reviews_df[reviews_df['user_id'] == user_id]
            # Get items with positive sentiment or high rating
            liked_items = user_reviews[
                (user_reviews['sentiment'] == 'positive') | 
                (user_reviews['rating'] >= 4.0)
            ]['item_id'].tolist()
            user_profile = liked_items if liked_items else None
        
        recommendations = rec.recommend(
            user_id=user_id,
            user_profile=user_profile,
            top_k=top_k,
            explain=True
        )
        
        # Convert to response format
        rec_items = []
        for rec in recommendations:
            rec_items.append(RecommendationItem(
                item_id=rec['item_id'],
                score=rec['score'],
                sentiment_score=rec['sentiment_score'],
                content_score=rec['content_score'],
                collaborative_score=rec['collaborative_score'],
                explanation=rec.get('explanation'),
                name=rec.get('name'),
                description=rec.get('description'),
                location=rec.get('location'),
                tags=rec.get('tags', []) if isinstance(rec.get('tags'), list) else None
            ))
        
        return RecommendationResponse(
            recommendations=rec_items,
            user_id=user_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

