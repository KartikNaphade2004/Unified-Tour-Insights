"""
Admin API endpoints.
"""

from fastapi import APIRouter, HTTPException
from app.api.schemas import RetrainRequest, RetrainResponse, RecommenderConfig, ConfigResponse
from app.recommender.hybrid_recommender import HybridRecommender
import subprocess
import os
import pandas as pd

router = APIRouter(prefix="/api/admin", tags=["admin"])

RECOMMENDER_PATH = "models/recommender.pkl"
# Paths are relative to the backend directory
ITEMS_DB = "../data/items.csv"
REVIEWS_DB = "../data/reviews.csv"


@router.post("/retrain", response_model=RetrainResponse)
async def retrain_model(request: RetrainRequest):
    """
    Retrain the sentiment model.
    """
    try:
        # Build command
        cmd = ["python", "-m", "app.models.train_model"]
        
        if request.data_path:
            cmd.extend(["--data", request.data_path])
        if request.epochs:
            cmd.extend(["--epochs", str(request.epochs)])
        if request.learning_rate:
            cmd.extend(["--learning_rate", str(request.learning_rate)])
        
        # Run training (in production, use a task queue)
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        )
        
        if result.returncode != 0:
            return RetrainResponse(
                status="error",
                message=f"Training failed: {result.stderr}",
                metrics=None
            )
        
        return RetrainResponse(
            status="success",
            message="Model retrained successfully",
            metrics=None  # Could parse from output
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/config", response_model=ConfigResponse)
async def get_config():
    """
    Get current recommender configuration.
    """
    try:
        if os.path.exists(RECOMMENDER_PATH):
            recommender = HybridRecommender.load(RECOMMENDER_PATH)
            config = RecommenderConfig(
                sentiment_weight=recommender.sentiment_weight,
                content_weight=recommender.content_weight,
                collaborative_weight=recommender.collaborative_weight
            )
        else:
            config = RecommenderConfig()  # Default
        
        return ConfigResponse(
            config=config,
            message="Configuration retrieved successfully"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/config", response_model=ConfigResponse)
async def update_config(config: RecommenderConfig):
    """
    Update recommender configuration.
    """
    try:
        # Validate weights sum to 1
        total = config.sentiment_weight + config.content_weight + config.collaborative_weight
        if abs(total - 1.0) > 1e-6:
            raise HTTPException(
                status_code=400,
                detail="Weights must sum to 1.0"
            )
        
        # Load or create recommender
        if os.path.exists(RECOMMENDER_PATH):
            recommender = HybridRecommender.load(RECOMMENDER_PATH)
        else:
            if not os.path.exists(ITEMS_DB) or not os.path.exists(REVIEWS_DB):
                raise HTTPException(
                    status_code=400,
                    detail="Recommender not initialized. Please ensure items and reviews data exist."
                )
            items_df = pd.read_csv(ITEMS_DB)
            reviews_df = pd.read_csv(REVIEWS_DB)
            recommender = HybridRecommender(
                sentiment_weight=config.sentiment_weight,
                content_weight=config.content_weight,
                collaborative_weight=config.collaborative_weight
            )
            recommender.fit(
                items_df=items_df,
                reviews_df=reviews_df,
                item_id_col='item_id',
                user_id_col='user_id',
                sentiment_col='sentiment_prob_positive',
                item_description_col='description'
            )
        
        # Update weights
        recommender.sentiment_weight = config.sentiment_weight
        recommender.content_weight = config.content_weight
        recommender.collaborative_weight = config.collaborative_weight
        
        # Save
        recommender.save(RECOMMENDER_PATH)
        
        return ConfigResponse(
            config=config,
            message="Configuration updated successfully"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/refresh_recommender")
async def refresh_recommender():
    """
    Refresh/re-fit the recommender with latest data.
    """
    try:
        if not os.path.exists(ITEMS_DB) or not os.path.exists(REVIEWS_DB):
            raise HTTPException(
                status_code=400,
                detail="Items and reviews data not found"
            )
        
        items_df = pd.read_csv(ITEMS_DB)
        reviews_df = pd.read_csv(REVIEWS_DB)
        
        # Load existing config or use defaults
        if os.path.exists(RECOMMENDER_PATH):
            recommender = HybridRecommender.load(RECOMMENDER_PATH)
        else:
            recommender = HybridRecommender()
        
        # Re-fit
        recommender.fit(
            items_df=items_df,
            reviews_df=reviews_df,
            item_id_col='item_id',
            user_id_col='user_id',
            sentiment_col='sentiment_prob_positive',
            item_description_col='description'
        )
        
        # Save
        recommender.save(RECOMMENDER_PATH)
        
        return {"status": "success", "message": "Recommender refreshed successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

