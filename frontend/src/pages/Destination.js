import React, { useState, useEffect } from 'react';
import { useParams } from 'react-router-dom';
import {
  getDestinationAnalytics,
  getReviews,
} from '../api';
import {
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';

function Destination() {
  const { id } = useParams();
  const [analytics, setAnalytics] = useState(null);
  const [reviews, setReviews] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  const loadData = async () => {
    try {
      setLoading(true);
      const [analyticsData, reviewsData] = await Promise.all([
        getDestinationAnalytics(id),
        getReviews(id),
      ]);
      setAnalytics(analyticsData);
      setReviews(reviewsData);
    } catch (error) {
      console.error('Error loading destination data:', error);
    } finally {
      setLoading(false);
    }
  };

  const getSentimentClass = (sentiment) => {
    return `sentiment-${sentiment.toLowerCase()}`;
  };

  const COLORS = {
    positive: '#28a745',
    neutral: '#ffc107',
    negative: '#dc3545',
  };

  if (loading) {
    return (
      <div className="container">
        <div className="loading">Loading destination data...</div>
      </div>
    );
  }

  if (!analytics) {
    return (
      <div className="container">
        <div className="error">Destination not found</div>
      </div>
    );
  }

  // Prepare data for charts
  const sentimentData = Object.entries(analytics.sentiment_distribution).map(
    ([name, value]) => ({ name, value })
  );

  const trendsData = analytics.recent_trends.map((trend) => ({
    date: trend.date,
    sentiment: (trend.avg_sentiment * 100).toFixed(1),
    reviews: trend.review_count,
  }));

  const title = analytics.name || analytics.destination_id || id;

  return (
    <div>
      <div className="page-header">
        <div className="container">
          <h1>{title}</h1>
          <p>
            Sentiment‑driven insights for this destination based on{" "}
            <strong>{analytics.total_reviews}</strong> real tourist reviews.
          </p>
        </div>
      </div>

      <div className="container">
        {/* Stats */}
        <div className="stats">
          <div className="stat-card">
            <h3>Total Reviews</h3>
            <div className="value">{analytics.total_reviews}</div>
          </div>
          <div className="stat-card">
            <h3>Average Sentiment</h3>
            <div className="value">
              {(analytics.average_sentiment * 100).toFixed(1)}%
            </div>
          </div>
          {analytics.average_rating && (
            <div className="stat-card">
              <h3>Average Rating</h3>
              <div className="value">{analytics.average_rating.toFixed(1)}</div>
            </div>
          )}
        </div>

        {/* Charts */}
        <div className="grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
          <div className="card">
            <h3>Sentiment Distribution</h3>
            <ResponsiveContainer width="100%" height={300}>
              <PieChart>
                <Pie
                  data={sentimentData}
                  cx="50%"
                  cy="50%"
                  labelLine={false}
                  label={({ name, percent }) =>
                    `${name}: ${(percent * 100).toFixed(0)}%`
                  }
                  outerRadius={80}
                  fill="#8884d8"
                  dataKey="value"
                >
                  {sentimentData.map((entry, index) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={COLORS[entry.name] || '#8884d8'}
                    />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>

          {trendsData.length > 0 && (
            <div className="card">
              <h3>Recent Trends</h3>
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={trendsData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="date" />
                  <YAxis />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="sentiment" fill="#8884d8" name="Sentiment %" />
                  <Bar dataKey="reviews" fill="#82ca9d" name="Review Count" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* Top Keywords */}
        {analytics.top_keywords && analytics.top_keywords.length > 0 && (
          <div className="card">
            <h3>Top Keywords</h3>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
              {analytics.top_keywords.map((kw, idx) => (
                <span
                  key={idx}
                  style={{
                    padding: '5px 10px',
                    background: '#f0f0f0',
                    borderRadius: '4px',
                  }}
                >
                  {kw.word} ({kw.count})
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Reviews */}
        <div className="card">
          <h3>Recent Reviews</h3>
          {reviews.length === 0 ? (
            <p>No reviews yet.</p>
          ) : (
            reviews.map((review) => (
              <div
                key={review.id}
                className={`review-item ${getSentimentClass(review.sentiment)}`}
              >
                <div className="review-header">
                  <span className={`sentiment-badge sentiment-${review.sentiment.toLowerCase()}`}>
                    {review.sentiment}
                  </span>
                  {review.rating && <span>Rating: {review.rating}/5</span>}
                </div>
                <div className="review-text">{review.text}</div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

export default Destination;

