"""
Text preprocessing pipeline for tourist reviews.
Handles normalization, decontracting, tokenization, and domain-specific cleaning.
"""

import re
import string
import unicodedata
from typing import List, Optional
import pickle
import os

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class TextPreprocessor:
    """Preprocesses text for sentiment analysis."""
    
    # Domain-specific stopwords (optional removal)
    DOMAIN_STOPWORDS = {
        'hotel', 'room', 'stay', 'stayed', 'booking', 'booked',
        'reservation', 'check', 'checked', 'in', 'out', 'night', 'nights'
    }
    
    # Contraction mappings
    CONTRACTIONS = {
        "don't": "do not", "won't": "will not", "can't": "cannot",
        "n't": " not", "'re": " are", "'ve": " have", "'ll": " will",
        "'d": " would", "'m": " am", "it's": "it is", "that's": "that is",
        "what's": "what is", "who's": "who is", "where's": "where is",
        "when's": "when is", "why's": "why is", "how's": "how is",
        "let's": "let us", "i'm": "i am", "you're": "you are",
        "he's": "he is", "she's": "she is", "we're": "we are",
        "they're": "they are", "i've": "i have", "you've": "you have",
        "we've": "we have", "they've": "they have", "i'd": "i would",
        "you'd": "you would", "he'd": "he would", "she'd": "she would",
        "we'd": "we would", "they'd": "they would", "i'll": "i will",
        "you'll": "you will", "he'll": "he will", "she'll": "she will",
        "we'll": "we will", "they'll": "they will"
    }
    
    def __init__(self, 
                 remove_domain_stopwords: bool = False,
                 remove_generic_stopwords: bool = False,
                 max_length: int = 200):
        """
        Initialize preprocessor.
        
        Args:
            remove_domain_stopwords: Whether to remove domain-specific stopwords
            remove_generic_stopwords: Whether to remove generic stopwords
            max_length: Maximum sequence length
        """
        self.remove_domain_stopwords = remove_domain_stopwords
        self.remove_generic_stopwords = remove_generic_stopwords
        self.max_length = max_length
        
        # Load stopwords
        try:
            self.generic_stopwords = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            self.generic_stopwords = set(stopwords.words('english'))
        
        # Compile regex patterns
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.phone_pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
        self.repeated_chars_pattern = re.compile(r'(.)\1{2,}')
        self.digit_pattern = re.compile(r'\d+')
        
    def normalize_text(self, text: str) -> str:
        """Normalize text: lowercase, remove HTML, URLs, emails, phone numbers."""
        if not isinstance(text, str):
            text = str(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = self.url_pattern.sub('', text)
        
        # Remove emails
        text = self.email_pattern.sub('', text)
        
        # Remove phone numbers
        text = self.phone_pattern.sub('', text)
        
        # Unicode normalization (NFKC)
        text = unicodedata.normalize('NFKC', text)
        
        # Remove emojis (basic approach)
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+", flags=re.UNICODE
        )
        text = emoji_pattern.sub('', text)
        
        return text.strip()
    
    def decontract(self, text: str) -> str:
        """Expand contractions."""
        for contraction, expansion in self.CONTRACTIONS.items():
            text = text.replace(contraction, expansion)
        return text
    
    def normalize_characters(self, text: str) -> str:
        """Normalize repeated characters and handle special tokens."""
        # Normalize repeated characters (soooo -> soo)
        text = self.repeated_chars_pattern.sub(r'\1\1', text)
        
        # Replace digits with <NUM> token
        text = self.digit_pattern.sub('<NUM>', text)
        
        return text
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stopwords if configured."""
        if not self.remove_generic_stopwords and not self.remove_domain_stopwords:
            return tokens
        
        stopwords_to_remove = set()
        if self.remove_generic_stopwords:
            stopwords_to_remove.update(self.generic_stopwords)
        if self.remove_domain_stopwords:
            stopwords_to_remove.update(self.DOMAIN_STOPWORDS)
        
        return [token for token in tokens if token not in stopwords_to_remove]
    
    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline.
        
        Args:
            text: Raw text input
            
        Returns:
            Preprocessed text string
        """
        # Normalize
        text = self.normalize_text(text)
        
        # Decontract
        text = self.decontract(text)
        
        # Character normalization
        text = self.normalize_characters(text)
        
        # Tokenize
        try:
            tokens = word_tokenize(text)
        except:
            # Fallback to simple split
            tokens = text.split()
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Remove punctuation-only tokens and empty strings
        tokens = [token for token in tokens 
                 if token not in string.punctuation and token.strip()]
        
        # Join back
        text = ' '.join(tokens)
        
        return text
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """Preprocess a batch of texts."""
        return [self.preprocess(text) for text in texts]
    
    def save(self, filepath: str):
        """Save preprocessor configuration."""
        config = {
            'remove_domain_stopwords': self.remove_domain_stopwords,
            'remove_generic_stopwords': self.remove_generic_stopwords,
            'max_length': self.max_length
        }
        with open(filepath, 'wb') as f:
            pickle.dump(config, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'TextPreprocessor':
        """Load preprocessor configuration."""
        with open(filepath, 'rb') as f:
            config = pickle.load(f)
        return cls(**config)


class Tokenizer:
    """Tokenizes text and converts to sequences."""
    
    def __init__(self, max_length: int = 200, oov_token: str = '<OOV>'):
        """
        Initialize tokenizer.
        
        Args:
            max_length: Maximum sequence length
            oov_token: Token for out-of-vocabulary words
        """
        self.max_length = max_length
        self.oov_token = oov_token
        self.word_index = {}
        self.index_word = {}
        self.vocab_size = 0
        
    def fit_on_texts(self, texts: List[str]):
        """Build vocabulary from texts."""
        word_counts = {}
        for text in texts:
            words = text.split()
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
        
        # Sort by frequency
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Build word_index (1-indexed, 0 is reserved for padding)
        self.word_index = {self.oov_token: 1}
        for idx, (word, _) in enumerate(sorted_words, start=2):
            self.word_index[word] = idx
        
        # Build index_word
        self.index_word = {idx: word for word, idx in self.word_index.items()}
        self.vocab_size = len(self.word_index) + 1  # +1 for padding token 0
    
    def texts_to_sequences(self, texts: List[str]) -> List[List[int]]:
        """Convert texts to sequences of integers."""
        sequences = []
        for text in texts:
            words = text.split()
            sequence = [self.word_index.get(word, self.word_index[self.oov_token]) 
                       for word in words]
            sequences.append(sequence)
        return sequences
    
    def pad_sequences(self, sequences: List[List[int]], 
                     padding: str = 'post', 
                     truncating: str = 'post') -> List[List[int]]:
        """Pad or truncate sequences to max_length."""
        padded = []
        for seq in sequences:
            if len(seq) > self.max_length:
                if truncating == 'post':
                    seq = seq[:self.max_length]
                else:
                    seq = seq[-self.max_length:]
            else:
                pad_length = self.max_length - len(seq)
                if padding == 'post':
                    seq = seq + [0] * pad_length
                else:
                    seq = [0] * pad_length + seq
            padded.append(seq)
        return padded
    
    def save(self, filepath: str):
        """Save tokenizer."""
        data = {
            'word_index': self.word_index,
            'index_word': self.index_word,
            'vocab_size': self.vocab_size,
            'max_length': self.max_length,
            'oov_token': self.oov_token
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'Tokenizer':
        """Load tokenizer."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        tokenizer = cls(max_length=data['max_length'], oov_token=data['oov_token'])
        tokenizer.word_index = data['word_index']
        tokenizer.index_word = data['index_word']
        tokenizer.vocab_size = data['vocab_size']
        return tokenizer

