"""
Tests for recommendation system.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.app.recommender.hybrid_recommender import HybridRecommender


def test_recommender_initialization():
    """Test recommender initialization."""
    recommender = HybridRecommender(
        sentiment_weight=0.5,
        content_weight=0.3,
        collaborative_weight=0.2
    )
    
    assert recommender.sentiment_weight == 0.5
    assert recommender.content_weight == 0.3
    assert recommender.collaborative_weight == 0.2


def test_recommender_fit():
    """Test recommender fitting."""
    # Create sample data
    items_df = pd.DataFrame({
        'item_id': ['item1', 'item2', 'item3'],
        'description': [
            'Beautiful beach destination',
            'Urban city with great food',
            'Mountain retreat with nature'
        ],
        'name': ['Beach', 'City', 'Mountain'],
        'location': ['Tropical', 'Urban', 'Alpine']
    })
    
    reviews_df = pd.DataFrame({
        'item_id': ['item1', 'item1', 'item2', 'item3'],
        'user_id': ['user1', 'user2', 'user1', 'user2'],
        'sentiment_prob_positive': [0.9, 0.8, 0.7, 0.6],
        'rating': [5.0, 4.0, 4.5, 3.5]
    })
    
    recommender = HybridRecommender()
    recommender.fit(
        items_df=items_df,
        reviews_df=reviews_df,
        item_id_col='item_id',
        user_id_col='user_id',
        sentiment_col='sentiment_prob_positive',
        item_description_col='description'
    )
    
    assert recommender.items_df is not None
    assert recommender.reviews_df is not None
    assert len(recommender.item_to_idx) == 3


def test_recommender_recommend():
    """Test recommendation generation."""
    # Create sample data
    items_df = pd.DataFrame({
        'item_id': ['item1', 'item2', 'item3'],
        'description': [
            'Beautiful beach destination',
            'Urban city with great food',
            'Mountain retreat with nature'
        ],
        'name': ['Beach', 'City', 'Mountain']
    })
    
    reviews_df = pd.DataFrame({
        'item_id': ['item1', 'item1', 'item2'],
        'user_id': ['user1', 'user2', 'user1'],
        'sentiment_prob_positive': [0.9, 0.8, 0.7],
        'rating': [5.0, 4.0, 4.5]
    })
    
    recommender = HybridRecommender()
    recommender.fit(
        items_df=items_df,
        reviews_df=reviews_df,
        item_id_col='item_id',
        user_id_col='user_id',
        sentiment_col='sentiment_prob_positive',
        item_description_col='description'
    )
    
    # Get recommendations
    recommendations = recommender.recommend(user_id='user1', top_k=2)
    
    assert len(recommendations) <= 2
    assert all('item_id' in rec for rec in recommendations)
    assert all('score' in rec for rec in recommendations)

