"""
Sentiment analysis API endpoints.
"""

from fastapi import APIRouter, HTTPException
from app.api.schemas import (
    SentimentPredictionRequest,
    SentimentPredictionResponse
)
from app.models.sentiment_predictor import SentimentPredictor
from typing import Optional

router = APIRouter(prefix="/api", tags=["sentiment"])

# Global predictor (loaded on startup)
predictor: Optional[SentimentPredictor] = None


def get_predictor() -> SentimentPredictor:
    """Get or initialize sentiment predictor."""
    global predictor
    if predictor is None:
        predictor = SentimentPredictor.load()
    return predictor


@router.post("/predict_sentiment", response_model=SentimentPredictionResponse)
async def predict_sentiment(request: SentimentPredictionRequest):
    """
    Predict sentiment for a review text.
    """
    try:
        pred = get_predictor()
        result = pred.predict(request.review_text)
        
        return SentimentPredictionResponse(
            sentiment=result['sentiment'],
            probabilities=result['probabilities'],
            confidence=result['confidence']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

