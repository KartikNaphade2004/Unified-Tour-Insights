"""
Pydantic schemas for API requests and responses.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class SentimentPredictionRequest(BaseModel):
    review_text: str = Field(..., description="Review text to analyze")
    user_id: Optional[str] = Field(None, description="Optional user ID")
    item_id: Optional[str] = Field(None, description="Optional item/destination ID")


class SentimentPredictionResponse(BaseModel):
    sentiment: str = Field(..., description="Predicted sentiment label")
    probabilities: Dict[str, float] = Field(..., description="Class probabilities")
    confidence: float = Field(..., description="Confidence score")


class ReviewCreate(BaseModel):
    user_id: str = Field(..., description="User ID")
    item_id: str = Field(..., description="Item/Destination ID")
    text: str = Field(..., description="Review text")
    rating: Optional[float] = Field(None, ge=1.0, le=5.0, description="Rating (1-5)")


class ReviewResponse(BaseModel):
    id: str
    user_id: str
    item_id: str
    text: str
    rating: Optional[float]
    sentiment: str
    created_at: datetime


class RecommendationRequest(BaseModel):
    user_id: Optional[str] = Field(None, description="User ID for personalized recommendations")
    top_k: int = Field(10, ge=1, le=100, description="Number of recommendations")


class RecommendationItem(BaseModel):
    item_id: str
    score: float
    sentiment_score: float
    content_score: float
    collaborative_score: float
    explanation: Optional[str]
    name: Optional[str]
    description: Optional[str]
    location: Optional[str]
    tags: Optional[List[str]]


class RecommendationResponse(BaseModel):
    recommendations: List[RecommendationItem]
    user_id: Optional[str]


class DestinationAnalytics(BaseModel):
    destination_id: str
    total_reviews: int
    average_sentiment: float
    sentiment_distribution: Dict[str, int]
    average_rating: Optional[float]
    recent_trends: List[Dict[str, Any]]
    top_keywords: List[Dict[str, Any]]


class RetrainRequest(BaseModel):
    data_path: Optional[str] = Field(None, description="Path to training data")
    epochs: Optional[int] = Field(30, ge=1, le=100)
    learning_rate: Optional[float] = Field(1e-3, gt=0)


class RetrainResponse(BaseModel):
    status: str
    message: str
    metrics: Optional[Dict[str, float]]


class RecommenderConfig(BaseModel):
    sentiment_weight: float = Field(0.5, ge=0, le=1)
    content_weight: float = Field(0.3, ge=0, le=1)
    collaborative_weight: float = Field(0.2, ge=0, le=1)


class ConfigResponse(BaseModel):
    config: RecommenderConfig
    message: str

