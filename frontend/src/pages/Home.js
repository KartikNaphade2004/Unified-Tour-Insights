import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { getRecommendations, predictSentiment, addReview } from '../api';
import './Home.css';

function Home() {
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(true);
  const [reviewText, setReviewText] = useState('');
  const [sentimentResult, setSentimentResult] = useState(null);
  const [showReviewForm, setShowReviewForm] = useState(false);
  const [reviewForm, setReviewForm] = useState({
    user_id: '',
    item_id: '',
    text: '',
    rating: '',
  });
  const navigate = useNavigate();

  useEffect(() => {
    loadRecommendations();
  }, []);

  const loadRecommendations = async () => {
    try {
      setLoading(true);
      const data = await getRecommendations(null, 12);
      setRecommendations(data.recommendations || []);
    } catch (error) {
      console.error('Error loading recommendations:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleSentimentCheck = async () => {
    if (!reviewText.trim()) return;
    try {
      const result = await predictSentiment(reviewText);
      setSentimentResult(result);
    } catch (error) {
      console.error('Error predicting sentiment:', error);
      alert('Error predicting sentiment');
    }
  };

  const handleSubmitReview = async (e) => {
    e.preventDefault();
    try {
      await addReview({
        ...reviewForm,
        rating: reviewForm.rating ? parseFloat(reviewForm.rating) : null,
      });
      alert('Review submitted successfully!');
      setReviewForm({ user_id: '', item_id: '', text: '', rating: '' });
      setShowReviewForm(false);
      loadRecommendations();
    } catch (error) {
      console.error('Error submitting review:', error);
      alert('Error submitting review');
    }
  };

  const getSentimentClass = (sentiment) => {
    return `sentiment-badge sentiment-${sentiment.toLowerCase()}`;
  };

  return (
    <div>
      <div className="page-header">
        <div className="container hero-layout">
          <div className="hero-copy">
            <h1>Unified Tour Insights</h1>
            <p className="hero-subtitle">
              One platform that understands every review so{" "}
              <strong>tourists</strong> get trustworthy, personalized suggestions
              and <strong>businesses</strong> see exactly what guests love or hate.
            </p>
            <div className="hero-pills">
              <span className="hero-pill hero-pill-tourist">For Tourists</span>
              <span className="hero-pill hero-pill-business">For Businesses</span>
            </div>
            <div className="hero-actions">
              <button
                className="btn btn-primary"
                onClick={() => document.getElementById("recommendations-section")?.scrollIntoView({ behavior: "smooth" })}
              >
                Explore Top Destinations
              </button>
              <button
                className="btn btn-secondary"
                onClick={() => navigate("/dashboard")}
              >
                Open Business Dashboard
              </button>
            </div>
          </div>
          <div className="hero-panel">
            <div className="hero-panel-card">
              <h3>How it works</h3>
              <ul>
                <li>Ingests millions of real tourist reviews</li>
                <li>Classifies each review as positive / neutral / negative</li>
                <li>Builds a sentiment-aware recommendation score for every city</li>
                <li>Explains <em>why</em> a destination is recommended</li>
              </ul>
            </div>
          </div>
        </div>
      </div>

      <div className="container">
        {/* Dual-column section: tourists vs businesses */}
        <div className="grid grid-two-columns">
          {/* Sentiment Checker for everyone */}
          <div className="card">
            <h2>Understand Any Review in Seconds</h2>
            <p className="section-subtitle">
              Paste a review from Google, Booking.com, or TripAdvisor and see how
              our model interprets it.
            </p>
            <textarea
              className="textarea"
              placeholder="Paste a customer review here to analyze sentiment..."
              value={reviewText}
              onChange={(e) => setReviewText(e.target.value)}
            />
            <button className="btn btn-primary" onClick={handleSentimentCheck}>
              Analyze Sentiment
            </button>
            {sentimentResult && (
              <div style={{ marginTop: '20px' }}>
                <div className={getSentimentClass(sentimentResult.sentiment)}>
                  {sentimentResult.sentiment}
                </div>
                <p>
                  Confidence:{" "}
                  {(sentimentResult.confidence * 100).toFixed(1)}%
                </p>
                <div style={{ marginTop: '10px' }}>
                  <strong>Class probabilities</strong>
                  <ul>
                    {Object.entries(sentimentResult.probabilities).map(
                      ([label, prob]) => (
                        <li key={label}>
                          {label}: {(prob * 100).toFixed(1)}%
                        </li>
                      )
                    )}
                  </ul>
                </div>
              </div>
            )}
          </div>

          {/* Review submission for tourists / guests */}
          <div className="card">
            <h2>Share Your Stay Experience</h2>
            <p className="section-subtitle">
              Every review you submit instantly feeds into our analytics and
              recommendation engine.
            </p>
            {!showReviewForm ? (
              <button
                className="btn btn-secondary"
                onClick={() => setShowReviewForm(true)}
              >
                Write a Review
              </button>
            ) : (
              <form onSubmit={handleSubmitReview}>
                <div className="form-group">
                  <label>User ID</label>
                  <input
                    className="input"
                    value={reviewForm.user_id}
                    onChange={(e) =>
                      setReviewForm({ ...reviewForm, user_id: e.target.value })
                    }
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Destination ID (city slug)</label>
                  <input
                    className="input"
                    placeholder="e.g. amer, bengaluru, ahmedabad"
                    value={reviewForm.item_id}
                    onChange={(e) =>
                      setReviewForm({ ...reviewForm, item_id: e.target.value })
                    }
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Review Text</label>
                  <textarea
                    className="textarea"
                    value={reviewForm.text}
                    onChange={(e) =>
                      setReviewForm({ ...reviewForm, text: e.target.value })
                    }
                    required
                  />
                </div>
                <div className="form-group">
                  <label>Rating (1-5, optional)</label>
                  <input
                    type="number"
                    className="input"
                    min="1"
                    max="5"
                    step="0.1"
                    value={reviewForm.rating}
                    onChange={(e) =>
                      setReviewForm({ ...reviewForm, rating: e.target.value })
                    }
                  />
                </div>
                <button type="submit" className="btn btn-primary">
                  Submit Review
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowReviewForm(false)}
                  style={{ marginLeft: '10px' }}
                >
                  Cancel
                </button>
              </form>
            )}
          </div>
        </div>

        {/* Recommendations */}
        <div className="card" id="recommendations-section">
          <h2>Top Recommendations</h2>
          <p className="section-subtitle">
            Built from real traveler sentiment and collaborative behavior – not
            just star averages.
          </p>
          {loading ? (
            <div className="loading">Loading recommendations...</div>
          ) : recommendations.length === 0 ? (
            <p>No recommendations available. Please add reviews and items first.</p>
          ) : (
            <div className="grid">
              {recommendations.map((rec) => (
                <div
                  key={rec.item_id}
                  className="destination-card"
                  onClick={() => navigate(`/destination/${rec.item_id}`)}
                >
                  <h3>{rec.name || rec.item_id}</h3>
                  <p>{rec.description || 'No description available'}</p>
                  <div>
                    <span className="sentiment-badge sentiment-positive">
                      Score: {rec.score.toFixed(2)}
                    </span>
                  </div>
                  {rec.explanation && (
                    <p style={{ fontSize: '14px', color: '#666', marginTop: '10px' }}>
                      {rec.explanation}
                    </p>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default Home;

