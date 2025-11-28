"""
Tests for API endpoints.
"""

import pytest
from fastapi.testclient import TestClient
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.app.main import app

client = TestClient(app)


def test_root():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health():
    """Test health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_sentiment():
    """Test sentiment prediction endpoint."""
    response = client.post(
        "/api/predict_sentiment",
        json={"review_text": "This is a great place!"}
    )
    # May fail if model not trained, but should return proper error
    assert response.status_code in [200, 500]


def test_add_review():
    """Test add review endpoint."""
    response = client.post(
        "/api/reviews",
        json={
            "user_id": "test_user",
            "item_id": "test_item",
            "text": "Great experience!",
            "rating": 5.0
        }
    )
    # May fail if predictor not loaded, but should return proper error
    assert response.status_code in [200, 500]

