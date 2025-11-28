"""
Tests for model components.
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.app.models.cnn_model import build_cnn_model, compile_model


def test_build_model():
    """Test model building."""
    vocab_size = 1000
    embedding_dim = 50
    max_length = 100
    num_classes = 3
    
    model = build_cnn_model(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_length=max_length,
        num_classes=num_classes
    )
    
    assert model is not None
    assert model.input_shape == (None, max_length)
    assert model.output_shape == (None, num_classes)


def test_compile_model():
    """Test model compilation."""
    vocab_size = 100
    embedding_dim = 50
    max_length = 50
    num_classes = 3
    
    model = build_cnn_model(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_length=max_length,
        num_classes=num_classes
    )
    
    model = compile_model(model, learning_rate=1e-3, num_classes=num_classes)
    
    assert model.optimizer is not None
    assert model.loss is not None


def test_model_prediction():
    """Test model prediction."""
    vocab_size = 100
    embedding_dim = 50
    max_length = 50
    num_classes = 3
    
    model = build_cnn_model(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_length=max_length,
        num_classes=num_classes
    )
    model = compile_model(model, learning_rate=1e-3, num_classes=num_classes)
    
    # Create dummy input
    X = np.random.randint(1, vocab_size, size=(5, max_length))
    
    # Predict
    predictions = model.predict(X, verbose=0)
    
    assert predictions.shape == (5, num_classes)
    assert np.allclose(predictions.sum(axis=1), 1.0, atol=1e-6)  # Probabilities sum to 1

