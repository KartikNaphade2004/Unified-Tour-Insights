import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const predictSentiment = async (reviewText) => {
  const response = await api.post('/api/predict_sentiment', {
    review_text: reviewText,
  });
  return response.data;
};

export const addReview = async (review) => {
  const response = await api.post('/api/reviews', review);
  return response.data;
};

export const getReviews = async (itemId) => {
  const response = await api.get(`/api/reviews/${itemId}`);
  return response.data;
};

export const getRecommendations = async (userId = null, topK = 10) => {
  const params = { top_k: topK };
  if (userId) params.user_id = userId;
  const response = await api.get('/api/recommendations', { params });
  return response.data;
};

export const getDestinationAnalytics = async (destinationId) => {
  const response = await api.get(`/api/analytics/destination/${destinationId}`);
  return response.data;
};

export const getItems = async () => {
  // This would typically come from a database/API
  // For now, we'll use a mock or fetch from a file
  return [];
};

export const retrainModel = async (config) => {
  const response = await api.post('/api/admin/retrain', config);
  return response.data;
};

export const getConfig = async () => {
  const response = await api.get('/api/admin/config');
  return response.data;
};

export const updateConfig = async (config) => {
  const response = await api.put('/api/admin/config', config);
  return response.data;
};

export const refreshRecommender = async () => {
  const response = await api.post('/api/admin/refresh_recommender');
  return response.data;
};

