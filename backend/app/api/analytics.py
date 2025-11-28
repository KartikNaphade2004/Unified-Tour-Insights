"""
Analytics API endpoints.
"""

from fastapi import APIRouter, HTTPException
from app.api.schemas import DestinationAnalytics
import pandas as pd
import os
from collections import Counter
from datetime import datetime, timedelta

router = APIRouter(prefix="/api/analytics", tags=["analytics"])

# Path is relative to the backend directory
REVIEWS_DB = "../data/reviews.csv"


def load_reviews() -> pd.DataFrame:
    """Load reviews."""
    if not os.path.exists(REVIEWS_DB):
        raise HTTPException(status_code=404, detail="Reviews data not found")
    return pd.read_csv(REVIEWS_DB)


@router.get("/destination/{destination_id}", response_model=DestinationAnalytics)
async def get_destination_analytics(destination_id: str):
    """
    Get analytics for a specific destination.
    """
    try:
        df = load_reviews()
        dest_reviews = df[df['item_id'] == destination_id]
        
        if len(dest_reviews) == 0:
            raise HTTPException(status_code=404, detail="Destination not found")
        
        # Total reviews
        total_reviews = len(dest_reviews)
        
        # Average sentiment (convert to numeric)
        sentiment_map = {'positive': 1.0, 'neutral': 0.5, 'negative': 0.0}
        dest_reviews['sentiment_numeric'] = dest_reviews['sentiment'].map(sentiment_map)
        avg_sentiment = dest_reviews['sentiment_numeric'].mean()
        
        # Sentiment distribution
        sentiment_dist = dest_reviews['sentiment'].value_counts().to_dict()
        
        # Average rating
        avg_rating = dest_reviews['rating'].mean() if 'rating' in dest_reviews.columns else None
        
        # Recent trends (last 30 days)
        if 'created_at' in dest_reviews.columns:
            dest_reviews['created_at'] = pd.to_datetime(dest_reviews['created_at'])
            recent_reviews = dest_reviews[
                dest_reviews['created_at'] >= (datetime.now() - timedelta(days=30))
            ]
            
            # Group by date
            recent_reviews['date'] = recent_reviews['created_at'].dt.date
            trends = recent_reviews.groupby('date').agg({
                'sentiment_numeric': 'mean',
                'id': 'count'
            }).reset_index()
            trends.columns = ['date', 'avg_sentiment', 'review_count']
            trends_list = trends.to_dict('records')
        else:
            trends_list = []
        
        # Top keywords (simple word frequency)
        from collections import Counter
        all_text = ' '.join(dest_reviews['text'].astype(str).tolist())
        words = all_text.lower().split()
        # Remove common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'was', 'are', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'hotel', 'room', 'stay', 'stayed'}
        words = [w for w in words if w not in stop_words and len(w) > 3]
        word_freq = Counter(words).most_common(10)
        top_keywords = [{'word': word, 'count': count} for word, count in word_freq]
        
        return DestinationAnalytics(
            destination_id=destination_id,
            total_reviews=total_reviews,
            average_sentiment=float(avg_sentiment),
            sentiment_distribution=sentiment_dist,
            average_rating=float(avg_rating) if avg_rating is not None else None,
            recent_trends=trends_list,
            top_keywords=top_keywords
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

