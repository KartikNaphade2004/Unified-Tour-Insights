"""
Hybrid recommendation system combining sentiment, content-based, and collaborative filtering.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import implicit
import pickle
import os


class HybridRecommender:
    """
    Hybrid recommendation system.
    
    Combines:
    1. Sentiment-based scoring
    2. Content-based filtering (TF-IDF)
    3. Collaborative filtering (ALS)
    """
    
    def __init__(self,
                 sentiment_weight: float = 0.5,
                 content_weight: float = 0.3,
                 collaborative_weight: float = 0.2):
        """
        Initialize recommender.
        
        Args:
            sentiment_weight: Weight for sentiment score
            content_weight: Weight for content-based score
            collaborative_weight: Weight for collaborative score
        """
        assert abs(sentiment_weight + content_weight + collaborative_weight - 1.0) < 1e-6, \
            "Weights must sum to 1.0"
        
        self.sentiment_weight = sentiment_weight
        self.content_weight = content_weight
        self.collaborative_weight = collaborative_weight
        
        # Data storage
        self.items_df = None  # Item metadata
        self.reviews_df = None  # Reviews with sentiment
        self.user_item_matrix = None  # User-item interaction matrix
        
        # Models
        self.tfidf_vectorizer = None
        self.item_vectors = None
        self.als_model = None
        
        # Mappings
        self.user_to_idx = {}
        self.idx_to_user = {}
        self.item_to_idx = {}
        self.idx_to_item = {}
        
    def fit(self, 
            items_df: pd.DataFrame,
            reviews_df: pd.DataFrame,
            item_id_col: str = 'item_id',
            user_id_col: str = 'user_id',
            sentiment_col: str = 'sentiment_prob_positive',
            item_description_col: str = 'description'):
        """
        Fit the recommender on data.
        
        Args:
            items_df: DataFrame with item metadata
            reviews_df: DataFrame with reviews and sentiment scores
            item_id_col: Column name for item IDs
            user_id_col: Column name for user IDs
            sentiment_col: Column name for positive sentiment probability
            item_description_col: Column name for item descriptions
        """
        self.items_df = items_df.copy()
        self.reviews_df = reviews_df.copy()
        
        # Create mappings
        unique_items = items_df[item_id_col].unique()
        unique_users = reviews_df[user_id_col].dropna().unique()
        
        self.item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        
        # 1. Sentiment-based scoring (pre-compute per item)
        print("Computing sentiment scores...")
        self._compute_sentiment_scores(item_id_col, sentiment_col)
        
        # 2. Content-based filtering
        print("Fitting content-based model...")
        self._fit_content_based(item_id_col, item_description_col)
        
        # 3. Collaborative filtering
        print("Fitting collaborative filtering model...")
        self._fit_collaborative(item_id_col, user_id_col)
        
        print("Recommender fitted successfully!")
    
    def _compute_sentiment_scores(self, item_id_col: str, sentiment_col: str):
        """Compute sentiment scores per item."""
        # Aggregate sentiment scores per item
        item_sentiments = self.reviews_df.groupby(item_id_col)[sentiment_col].agg([
            'mean', 'count'
        ]).reset_index()
        item_sentiments.columns = [item_id_col, 'sentiment_score', 'review_count']
        
        # Normalize sentiment score to [0, 1]
        item_sentiments['sentiment_score'] = (item_sentiments['sentiment_score'] + 1) / 2
        
        # Merge with items
        self.items_df = self.items_df.merge(
            item_sentiments,
            on=item_id_col,
            how='left'
        )
        self.items_df['sentiment_score'] = self.items_df['sentiment_score'].fillna(0.5)
        self.items_df['review_count'] = self.items_df['review_count'].fillna(0)
    
    def _fit_content_based(self, item_id_col: str, item_description_col: str):
        """Fit TF-IDF vectorizer on item descriptions."""
        # Combine description with other metadata if available
        descriptions = []
        for _, row in self.items_df.iterrows():
            desc = str(row.get(item_description_col, ''))
            # Add tags/keywords if available
            if 'tags' in row:
                desc += ' ' + ' '.join(str(row['tags']).split(','))
            if 'keywords' in row:
                desc += ' ' + str(row.get('keywords', ''))
            descriptions.append(desc)
        
        # Fit TF-IDF
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.item_vectors = self.tfidf_vectorizer.fit_transform(descriptions)
    
    def _fit_collaborative(self, item_id_col: str, user_id_col: str):
        """Fit ALS model for collaborative filtering."""
        # Create user-item matrix (implicit feedback: review presence)
        num_users = len(self.user_to_idx)
        num_items = len(self.item_to_idx)
        
        rows = []
        cols = []
        data = []
        
        for _, review in self.reviews_df.iterrows():
            user_id = review[user_id_col]
            item_id = review[item_id_col]
            
            if pd.notna(user_id) and item_id in self.item_to_idx:
                user_idx = self.user_to_idx[user_id]
                item_idx = self.item_to_idx[item_id]
                
                # Weight by rating if available, else 1.0
                weight = review.get('rating', 1.0) if 'rating' in review else 1.0
                
                rows.append(user_idx)
                cols.append(item_idx)
                data.append(float(weight))
        
        # Create sparse matrix
        self.user_item_matrix = csr_matrix((data, (rows, cols)), 
                                          shape=(num_users, num_items))
        
        # Fit ALS model
        self.als_model = implicit.als.AlternatingLeastSquares(
            factors=50,
            iterations=20,
            regularization=0.1,
            random_state=42
        )
        self.als_model.fit(self.user_item_matrix)
    
    def compute_sentiment_score(self, item_id: str) -> float:
        """Get sentiment score for an item."""
        if item_id in self.item_to_idx:
            idx = self.item_to_idx[item_id]
            item_row = self.items_df[self.items_df['item_id'] == item_id]
            if len(item_row) > 0:
                return float(item_row.iloc[0]['sentiment_score'])
        return 0.5  # Default neutral
    
    def compute_content_similarity(self, 
                                   user_profile: Optional[List[str]] = None,
                                   item_ids: Optional[List[str]] = None) -> np.ndarray:
        """
        Compute content-based similarity.
        
        Args:
            user_profile: List of item IDs the user liked (for user-based)
            item_ids: Specific items to score (if None, score all items)
            
        Returns:
            Array of similarity scores
        """
        if item_ids is None:
            # Score all items
            item_indices = list(range(len(self.items_df)))
        else:
            item_indices = [self.item_to_idx[iid] for iid in item_ids 
                          if iid in self.item_to_idx]
        
        if user_profile is not None and len(user_profile) > 0:
            # User-based: compute similarity to user's liked items
            user_item_ids = [iid for iid in user_profile if iid in self.item_to_idx]
            if len(user_item_ids) > 0:
                user_item_indices = [self.item_to_idx[iid] for iid in user_item_ids]
                user_vector = self.item_vectors[user_item_indices].mean(axis=0)
                similarities = cosine_similarity(user_vector, 
                                                self.item_vectors[item_indices])[0]
            else:
                similarities = np.zeros(len(item_indices))
        else:
            # No user profile: return uniform scores
            similarities = np.ones(len(item_indices)) * 0.5
        
        return similarities
    
    def compute_collaborative_score(self,
                                   user_id: str,
                                   item_ids: Optional[List[str]] = None) -> np.ndarray:
        """
        Compute collaborative filtering scores.
        
        Args:
            user_id: User ID
            item_ids: Specific items to score (if None, score all items)
            
        Returns:
            Array of scores
        """
        if user_id not in self.user_to_idx:
            # Cold-start user: return neutral scores
            if item_ids is None:
                return np.ones(len(self.items_df)) * 0.5
            else:
                return np.ones(len(item_ids)) * 0.5
        
        user_idx = self.user_to_idx[user_id]
        
        # Get recommendations from ALS
        recommendations, scores = self.als_model.recommend(
            user_idx,
            self.user_item_matrix[user_idx],
            N=len(self.items_df) if item_ids is None else len(item_ids),
            filter_already_liked_items=False
        )
        
        # Normalize scores to [0, 1]
        if len(scores) > 0:
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)
        
        # Map to item IDs
        if item_ids is None:
            # Return scores for all items in order
            item_scores = np.zeros(len(self.items_df))
            for rec_idx, score in zip(recommendations, scores):
                item_scores[rec_idx] = score
            return item_scores
        else:
            # Return scores for specific items
            item_scores = []
            for item_id in item_ids:
                if item_id in self.item_to_idx:
                    item_idx = self.item_to_idx[item_id]
                    if item_idx in recommendations:
                        score_idx = list(recommendations).index(item_idx)
                        item_scores.append(scores[score_idx])
                    else:
                        item_scores.append(0.0)
                else:
                    item_scores.append(0.0)
            return np.array(item_scores)
    
    def recommend(self,
                 user_id: Optional[str] = None,
                 user_profile: Optional[List[str]] = None,
                 top_k: int = 10,
                 item_ids: Optional[List[str]] = None,
                 explain: bool = True) -> List[Dict]:
        """
        Generate hybrid recommendations.
        
        Args:
            user_id: User ID for collaborative filtering
            user_profile: List of liked item IDs for content-based
            top_k: Number of recommendations
            item_ids: Specific items to consider (None = all items)
            explain: Whether to include explanation
            
        Returns:
            List of recommendation dictionaries
        """
        if item_ids is None:
            item_ids = list(self.item_to_idx.keys())
        
        # Compute component scores
        sentiment_scores = np.array([
            self.compute_sentiment_score(item_id) for item_id in item_ids
        ])
        
        content_scores = self.compute_content_similarity(user_profile, item_ids)
        
        collaborative_scores = self.compute_collaborative_score(user_id, item_ids)
        
        # Normalize all scores to [0, 1] if needed
        sentiment_scores = np.clip(sentiment_scores, 0, 1)
        content_scores = np.clip(content_scores, 0, 1)
        collaborative_scores = np.clip(collaborative_scores, 0, 1)
        
        # Weighted ensemble
        final_scores = (
            self.sentiment_weight * sentiment_scores +
            self.content_weight * content_scores +
            self.collaborative_weight * collaborative_scores
        )
        
        # Get top-k
        top_indices = np.argsort(final_scores)[::-1][:top_k]
        
        recommendations = []
        for idx in top_indices:
            item_id = item_ids[idx]
            rec = {
                'item_id': item_id,
                'score': float(final_scores[idx]),
                'sentiment_score': float(sentiment_scores[idx]),
                'content_score': float(content_scores[idx]),
                'collaborative_score': float(collaborative_scores[idx])
            }
            
            # Add explanation
            if explain:
                reasons = []
                if sentiment_scores[idx] > 0.7:
                    reasons.append("Highly positive reviews")
                if content_scores[idx] > 0.6:
                    reasons.append("Matches your preferences")
                if collaborative_scores[idx] > 0.6:
                    reasons.append("Liked by similar travelers")
                rec['explanation'] = '; '.join(reasons) if reasons else "Recommended for you"
            
            # Add item metadata
            item_row = self.items_df[self.items_df['item_id'] == item_id]
            if len(item_row) > 0:
                item_data = item_row.iloc[0].to_dict()
                rec.update({k: v for k, v in item_data.items() 
                           if k not in ['sentiment_score', 'review_count']})
            
            recommendations.append(rec)
        
        return recommendations
    
    def save(self, filepath: str):
        """Save recommender to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'HybridRecommender':
        """Load recommender from disk."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)

