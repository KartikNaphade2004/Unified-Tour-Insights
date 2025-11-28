"""
Embedding utilities for loading pretrained embeddings (GloVe, Word2Vec).
"""

import os
import numpy as np
from typing import Dict, Optional, Tuple
import pickle


class EmbeddingLoader:
    """Loads and manages pretrained word embeddings."""
    
    def __init__(self, embedding_dim: int = 100):
        """
        Initialize embedding loader.
        
        Args:
            embedding_dim: Dimension of embeddings (100, 200, 300 for GloVe)
        """
        self.embedding_dim = embedding_dim
        self.embeddings_index = {}
    
    def load_glove(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load GloVe embeddings from file.
        
        Args:
            filepath: Path to GloVe embedding file
            
        Returns:
            Dictionary mapping words to embedding vectors
        """
        print(f"Loading GloVe embeddings from {filepath}...")
        embeddings_index = {}
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                coefs = np.asarray(values[1:], dtype='float32')
                if len(coefs) == self.embedding_dim:
                    embeddings_index[word] = coefs
        
        self.embeddings_index = embeddings_index
        print(f"Loaded {len(embeddings_index)} word vectors.")
        return embeddings_index
    
    def load_word2vec(self, filepath: str, binary: bool = False) -> Dict[str, np.ndarray]:
        """
        Load Word2Vec embeddings.
        
        Args:
            filepath: Path to Word2Vec file
            binary: Whether file is in binary format
            
        Returns:
            Dictionary mapping words to embedding vectors
        """
        from gensim.models import KeyedVectors
        
        print(f"Loading Word2Vec embeddings from {filepath}...")
        model = KeyedVectors.load_word2vec_format(filepath, binary=binary)
        
        embeddings_index = {}
        for word in model.index_to_key:
            embeddings_index[word] = model[word]
        
        self.embeddings_index = embeddings_index
        print(f"Loaded {len(embeddings_index)} word vectors.")
        return embeddings_index
    
    def create_embedding_matrix(self, 
                                word_index: Dict[str, int],
                                vocab_size: int,
                                oov_strategy: str = 'random') -> np.ndarray:
        """
        Create embedding matrix for model.
        
        Args:
            word_index: Word to index mapping
            vocab_size: Vocabulary size
            oov_strategy: Strategy for OOV words ('random', 'zero', 'mean')
            
        Returns:
            Embedding matrix of shape (vocab_size, embedding_dim)
        """
        embedding_matrix = np.zeros((vocab_size, self.embedding_dim))
        
        # Calculate mean and std for random initialization
        all_embeddings = np.array(list(self.embeddings_index.values()))
        mean_embedding = np.mean(all_embeddings, axis=0)
        std_embedding = np.std(all_embeddings, axis=0)
        
        found_words = 0
        for word, idx in word_index.items():
            if word in self.embeddings_index:
                embedding_matrix[idx] = self.embeddings_index[word]
                found_words += 1
            else:
                # Handle OOV
                if oov_strategy == 'random':
                    embedding_matrix[idx] = np.random.normal(
                        mean_embedding, std_embedding, self.embedding_dim
                    )
                elif oov_strategy == 'zero':
                    embedding_matrix[idx] = np.zeros(self.embedding_dim)
                elif oov_strategy == 'mean':
                    embedding_matrix[idx] = mean_embedding
        
        print(f"Found embeddings for {found_words}/{len(word_index)} words.")
        return embedding_matrix
    
    def save_embedding_matrix(self, embedding_matrix: np.ndarray, filepath: str):
        """Save embedding matrix."""
        np.save(filepath, embedding_matrix)
        print(f"Saved embedding matrix to {filepath}")
    
    def load_embedding_matrix(self, filepath: str) -> np.ndarray:
        """Load embedding matrix."""
        embedding_matrix = np.load(filepath)
        print(f"Loaded embedding matrix from {filepath}")
        return embedding_matrix

