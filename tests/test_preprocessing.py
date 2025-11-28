"""
Tests for text preprocessing.
"""

import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.app.preprocessing.text_preprocessor import TextPreprocessor, Tokenizer


def test_preprocessor_normalize():
    """Test text normalization."""
    preprocessor = TextPreprocessor()
    
    text = "Check out https://example.com and email@test.com"
    result = preprocessor.normalize_text(text)
    assert "https://" not in result
    assert "email@test.com" not in result


def test_preprocessor_decontract():
    """Test contraction expansion."""
    preprocessor = TextPreprocessor()
    
    text = "I don't like it. It's not good."
    result = preprocessor.decontract(text)
    assert "don't" not in result or "do not" in result
    assert "It's" not in result or "It is" in result


def test_preprocessor_full():
    """Test full preprocessing pipeline."""
    preprocessor = TextPreprocessor()
    
    text = "I'm soooo happy! This is amazing!!!"
    result = preprocessor.preprocess(text)
    assert isinstance(result, str)
    assert len(result) > 0


def test_tokenizer():
    """Test tokenizer."""
    tokenizer = Tokenizer(max_length=10)
    
    texts = ["hello world", "test sentence here"]
    tokenizer.fit_on_texts(texts)
    
    assert tokenizer.vocab_size > 0
    assert len(tokenizer.word_index) > 0
    
    sequences = tokenizer.texts_to_sequences(["hello world"])
    assert len(sequences) == 1
    
    padded = tokenizer.pad_sequences(sequences)
    assert len(padded[0]) == 10


def test_tokenizer_save_load():
    """Test tokenizer save/load."""
    tokenizer = Tokenizer(max_length=20)
    texts = ["test one", "test two"]
    tokenizer.fit_on_texts(texts)
    
    # Save
    tokenizer.save("test_tokenizer.pkl")
    
    # Load
    loaded = Tokenizer.load("test_tokenizer.pkl")
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.max_length == tokenizer.max_length
    
    # Cleanup
    os.remove("test_tokenizer.pkl")

