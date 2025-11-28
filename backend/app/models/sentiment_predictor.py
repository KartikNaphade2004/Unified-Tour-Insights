"""
Sentiment predictor for inference.
"""

import os
import sys
import numpy as np
import pickle
from typing import Dict
import tensorflow.keras as keras
from tensorflow.keras.models import load_model

from app.preprocessing.text_preprocessor import TextPreprocessor, Tokenizer

# Avoid TensorFlow / Keras deep call stacks hitting the default recursion limit
sys.setrecursionlimit(10000)


class SentimentPredictor:
    """Predicts sentiment for review text."""
    
    def __init__(self,
                 model_path: str = 'models/sentiment_model/best_model.h5',
                 tokenizer_path: str = 'models/sentiment_model/tokenizer.pkl',
                 preprocessor_path: str = 'models/sentiment_model/preprocessor.pkl',
                 label_encoder_path: str = 'models/sentiment_model/label_encoder.pkl'):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to saved model
            tokenizer_path: Path to tokenizer
            preprocessor_path: Path to preprocessor
            label_encoder_path: Path to label encoder
        """
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.preprocessor_path = preprocessor_path
        self.label_encoder_path = label_encoder_path
        
        self.model = None
        self.tokenizer = None
        self.preprocessor = None
        self.label_encoder = None

    def _load_components(self):
        """Load model and preprocessing components from disk."""
        print(f"Loading model from {self.model_path}...")
        
        # Load model
        if os.path.exists(self.model_path):
            self.model = load_model(self.model_path)
        else:
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        
        # Load tokenizer
        if os.path.exists(self.tokenizer_path):
            self.tokenizer = Tokenizer.load(self.tokenizer_path)
        else:
            raise FileNotFoundError(f"Tokenizer not found at {self.tokenizer_path}")
        
        # Load preprocessor
        if os.path.exists(self.preprocessor_path):
            self.preprocessor = TextPreprocessor.load(self.preprocessor_path)
        else:
            # Use default preprocessor
            self.preprocessor = TextPreprocessor()
        
        # Load label encoder
        if os.path.exists(self.label_encoder_path):
            with open(self.label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
        else:
            raise FileNotFoundError(f"Label encoder not found at {self.label_encoder_path}")
        
        print("Model loaded successfully!")
        return self
    
    def predict(self, text: str) -> Dict:
        """
        Predict sentiment for text.
        
        Args:
            text: Review text
            
        Returns:
            Dictionary with sentiment, probabilities, and confidence
        """
        if self.model is None:
            self._load_components()
        
        # Preprocess
        preprocessed = self.preprocessor.preprocess(text)
        
        # Tokenize
        sequences = self.tokenizer.texts_to_sequences([preprocessed])
        X = np.array(self.tokenizer.pad_sequences(sequences))
        
        # Predict
        probabilities = self.model.predict(X, verbose=0)[0]
        
        # Get predicted class
        predicted_idx = np.argmax(probabilities)
        predicted_label = self.label_encoder.inverse_transform([predicted_idx])[0]
        
        # Get confidence
        confidence = float(probabilities[predicted_idx])
        
        # Create probabilities dict
        prob_dict = {
            label: float(prob) 
            for label, prob in zip(self.label_encoder.classes_, probabilities)
        }
        
        return {
            'sentiment': predicted_label,
            'probabilities': prob_dict,
            'confidence': confidence
        }
    
    @classmethod
    def load(cls, model_dir: str = 'models/sentiment_model') -> 'SentimentPredictor':
        """Create and load a predictor from a directory."""
        predictor = cls(
            model_path=os.path.join(model_dir, 'best_model.h5'),
            tokenizer_path=os.path.join(model_dir, 'tokenizer.pkl'),
            preprocessor_path=os.path.join(model_dir, 'preprocessor.pkl'),
            label_encoder_path=os.path.join(model_dir, 'label_encoder.pkl')
        )
        predictor._load_components()
        return predictor

