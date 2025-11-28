import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { getRecommendations } from '../api';
import './Dashboard.css';

function Dashboard() {
  const [userId, setUserId] = useState('');
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(false);
  const navigate = useNavigate();

  const handleGetRecommendations = async () => {
    if (!userId.trim()) {
      alert('Please enter a user ID');
      return;
    }
    try {
      setLoading(true);
      const data = await getRecommendations(userId, 20);
      setRecommendations(data.recommendations || []);
    } catch (error) {
      console.error('Error loading recommendations:', error);
      alert('Error loading recommendations');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div className="container">
          <h1>Business Dashboard</h1>
          <p>
            Discover which destinations delight or disappoint your guests, and why —
            powered by large‑scale review sentiment.
          </p>
        </div>
      </div>

      <div className="container">
        <div className="grid grid-two-columns">
          {/* User Recommendations */}
          <div className="card">
            <h2>Personalized Recommendations for a Guest</h2>
            <p className="section-subtitle">
              Type in any guest ID to see a trustworthy, sentiment‑aware list of
              destinations they are most likely to enjoy — and the reasons behind
              each suggestion.
            </p>
            <div style={{ display: 'flex', gap: '10px', marginBottom: '20px' }}>
              <input
                className="input"
                type="text"
                placeholder="Enter Guest / User ID (e.g. booking or CRM ID)"
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                style={{ flex: 1 }}
              />
              <button className="btn btn-primary" onClick={handleGetRecommendations}>
                Get Recommendations
              </button>
            </div>

            {loading ? (
              <div className="loading">Calculating recommendations...</div>
            ) : recommendations.length > 0 ? (
              <div>
                <h3>Recommended destinations for: {userId}</h3>
                <p className="section-subtitle">
                  Each score blends what this guest has liked before, how other
                  similar travelers behaved, and the overall tone of public reviews.
                </p>
                <div className="recommendations-table">
                  <table>
                    <thead>
                      <tr>
                        <th>Destination</th>
                        <th>Overall</th>
                        <th>Sentiment</th>
                        <th>Content</th>
                        <th>Collaborative</th>
                        <th>Why we suggest it</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {recommendations.map((rec) => (
                        <tr key={rec.item_id}>
                          <td>{rec.name || rec.item_id}</td>
                          <td>{rec.score.toFixed(3)}</td>
                          <td>{rec.sentiment_score.toFixed(3)}</td>
                          <td>{rec.content_score.toFixed(3)}</td>
                          <td>{rec.collaborative_score.toFixed(3)}</td>
                          <td>{rec.explanation || '-'}</td>
                          <td>
                            <button
                              className="btn btn-secondary"
                              onClick={() => navigate(`/destination/${rec.item_id}`)}
                            >
                              View
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : (
              <p>
                Enter a real guest or user identifier from your data and click{" "}
                <strong>Get Recommendations</strong> to see a sentiment‑driven
                itinerary you can confidently suggest to them.
              </p>
            )}
          </div>

          {/* Business summary / features */}
          <div className="card">
            <h2>What You Can Learn Here</h2>
            <ul className="dashboard-list">
              <li>
                Track which destinations have the strongest positive sentiment and
                which need attention.
              </li>
              <li>
                See how our model explains recommendations, so you can align your
                marketing with real guest language.
              </li>
              <li>
                Drill down into destination pages to inspect recent reviews, trends,
                and top keywords.
              </li>
              <li>
                Use Admin & Tuning to rebalance sentiment vs collaborative signals
                as your strategy evolves.
              </li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}

export default Dashboard;

