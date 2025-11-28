"""
Review management API endpoints.
"""

from fastapi import APIRouter, HTTPException
from app.api.schemas import ReviewCreate, ReviewResponse
from app.models.sentiment_predictor import SentimentPredictor
from datetime import datetime
import pandas as pd
import os
import uuid

router = APIRouter(prefix="/api", tags=["reviews"])

# CSV storage; path is relative to the backend directory
REVIEWS_DB = "../data/reviews.csv"

# Initialize predictor
predictor = None


def get_predictor():
    """Get sentiment predictor."""
    global predictor
    if predictor is None:
        try:
            predictor = SentimentPredictor.load()
        except Exception as e:
            print(f"Warning: Could not load predictor: {e}")
    return predictor


def load_reviews() -> pd.DataFrame:
    """Load reviews from CSV."""
    if os.path.exists(REVIEWS_DB):
        return pd.read_csv(REVIEWS_DB)
    else:
        # Create empty DataFrame
        df = pd.DataFrame(columns=['id', 'user_id', 'item_id', 'text', 'rating', 
                                  'sentiment', 'sentiment_prob_positive', 'created_at'])
        os.makedirs(os.path.dirname(REVIEWS_DB), exist_ok=True)
        df.to_csv(REVIEWS_DB, index=False)
        return df


def save_review(review: ReviewCreate) -> ReviewResponse:
    """Save a new review."""
    # Get sentiment prediction
    pred = get_predictor()
    if pred:
        sentiment_result = pred.predict(review.text)
        sentiment = sentiment_result['sentiment']
        sentiment_prob_positive = sentiment_result['probabilities'].get('positive', 0.0)
    else:
        sentiment = 'neutral'
        sentiment_prob_positive = 0.5
    
    # Create review record
    review_id = str(uuid.uuid4())
    review_data = {
        'id': review_id,
        'user_id': review.user_id,
        'item_id': review.item_id,
        'text': review.text,
        'rating': review.rating,
        'sentiment': sentiment,
        'sentiment_prob_positive': sentiment_prob_positive,
        'created_at': datetime.now().isoformat()
    }
    
    # Load existing reviews
    df = load_reviews()
    
    # Append new review
    new_row = pd.DataFrame([review_data])
    df = pd.concat([df, new_row], ignore_index=True)
    
    # Save
    df.to_csv(REVIEWS_DB, index=False)
    
    return ReviewResponse(
        id=review_id,
        user_id=review.user_id,
        item_id=review.item_id,
        text=review.text,
        rating=review.rating,
        sentiment=sentiment,
        created_at=datetime.fromisoformat(review_data['created_at'])
    )


@router.post("/reviews", response_model=ReviewResponse)
async def add_review(review: ReviewCreate):
    """
    Add a new review.
    """
    try:
        return save_review(review)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/reviews/{item_id}", response_model=list[ReviewResponse])
async def get_reviews(item_id: str, limit: int = 50):
    """
    Get reviews for a specific item.
    """
    try:
        df = load_reviews()
        item_reviews = df[df['item_id'] == item_id].tail(limit)
        
        reviews = []
        for _, row in item_reviews.iterrows():
            reviews.append(ReviewResponse(
                id=str(row['id']),
                user_id=str(row['user_id']),
                item_id=str(row['item_id']),
                text=str(row['text']),
                rating=float(row['rating']) if pd.notna(row['rating']) else None,
                sentiment=str(row['sentiment']),
                created_at=datetime.fromisoformat(str(row['created_at']))
            ))
        
        return reviews
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

