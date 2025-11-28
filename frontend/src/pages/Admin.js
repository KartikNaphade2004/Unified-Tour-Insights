import React, { useState, useEffect } from 'react';
import { getConfig, updateConfig, retrainModel, refreshRecommender } from '../api';
import './Admin.css';

function Admin() {
  const [config, setConfig] = useState({
    sentiment_weight: 0.5,
    content_weight: 0.3,
    collaborative_weight: 0.2,
  });
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState('');

  useEffect(() => {
    loadConfig();
  }, []);

  const loadConfig = async () => {
    try {
      const data = await getConfig();
      setConfig(data.config);
    } catch (error) {
      console.error('Error loading config:', error);
    }
  };

  const handleUpdateConfig = async () => {
    const total = config.sentiment_weight + config.content_weight + config.collaborative_weight;
    if (Math.abs(total - 1.0) > 0.01) {
      alert('Weights must sum to 1.0');
      return;
    }

    try {
      setLoading(true);
      setMessage('');
      await updateConfig(config);
      setMessage('Configuration updated successfully!');
    } catch (error) {
      console.error('Error updating config:', error);
      setMessage('Error updating configuration');
    } finally {
      setLoading(false);
    }
  };

  const handleRetrain = async () => {
    if (!window.confirm('This will retrain the model. Continue?')) {
      return;
    }

    try {
      setLoading(true);
      setMessage('');
      const result = await retrainModel({});
      setMessage(result.message || 'Model retraining started');
    } catch (error) {
      console.error('Error retraining model:', error);
      setMessage('Error starting model retraining');
    } finally {
      setLoading(false);
    }
  };

  const handleRefreshRecommender = async () => {
    try {
      setLoading(true);
      setMessage('');
      await refreshRecommender();
      setMessage('Recommender refreshed successfully!');
    } catch (error) {
      console.error('Error refreshing recommender:', error);
      setMessage('Error refreshing recommender');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div className="container">
          <h1>Admin Panel</h1>
          <p>Manage model and recommender settings</p>
        </div>
      </div>

      <div className="container">
        {message && (
          <div className={message.includes('Error') ? 'error' : 'success'}>
            {message}
          </div>
        )}

        {/* Recommender Configuration */}
        <div className="card">
          <h2>Hybrid Recommender Tuning</h2>
          <p className="section-subtitle">
            Control how much <strong>sentiment</strong>, <strong>content similarity</strong>,
            and <strong>collaborative signals</strong> contribute to the final ranking.
          </p>

          <div className="form-group">
            <label>
              Sentiment Weight: {config.sentiment_weight.toFixed(2)}
            </label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.1"
              value={config.sentiment_weight}
              onChange={(e) => {
                const newVal = parseFloat(e.target.value);
                const remaining = 1.0 - newVal;
                const contentRatio = config.content_weight / (config.content_weight + config.collaborative_weight || 1);
                const collabRatio = config.collaborative_weight / (config.content_weight + config.collaborative_weight || 1);
                setConfig({
                  sentiment_weight: newVal,
                  content_weight: remaining * contentRatio,
                  collaborative_weight: remaining * collabRatio,
                });
              }}
              style={{ width: '100%' }}
            />
          </div>

          <div className="form-group">
            <label>
              Content-Based Weight: {config.content_weight.toFixed(2)}
            </label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.1"
              value={config.content_weight}
              onChange={(e) => {
                const newVal = parseFloat(e.target.value);
                const remaining = 1.0 - config.sentiment_weight - newVal;
                setConfig({
                  ...config,
                  content_weight: newVal,
                  collaborative_weight: Math.max(0, remaining),
                });
              }}
              style={{ width: '100%' }}
            />
          </div>

          <div className="form-group">
            <label>
              Collaborative Weight: {config.collaborative_weight.toFixed(2)}
            </label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.1"
              value={config.collaborative_weight}
              onChange={(e) => {
                const newVal = parseFloat(e.target.value);
                const remaining = 1.0 - config.sentiment_weight - newVal;
                setConfig({
                  ...config,
                  collaborative_weight: newVal,
                  content_weight: Math.max(0, remaining),
                });
              }}
              style={{ width: '100%' }}
            />
          </div>

          <div style={{ marginTop: '20px' }}>
            <strong>Total: </strong>
            {(config.sentiment_weight + config.content_weight + config.collaborative_weight).toFixed(2)}
          </div>

          <button
            className="btn btn-primary"
            onClick={handleUpdateConfig}
            disabled={loading}
            style={{ marginTop: '20px' }}
          >
            Update Configuration
          </button>
        </div>

        {/* Model Management */}
        <div className="card">
          <h2>Model Management</h2>
          <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
            <button
              className="btn btn-primary"
              onClick={handleRetrain}
              disabled={loading}
            >
              Retrain Sentiment Model
            </button>
            <button
              className="btn btn-secondary"
              onClick={handleRefreshRecommender}
              disabled={loading}
            >
              Refresh Recommender
            </button>
          </div>
          <p style={{ marginTop: '20px', color: '#666' }}>
            Retrain the sentiment model with new data or refresh the recommender system.
          </p>
        </div>

        {/* Instructions */}
        <div className="card">
          <h2>Admin Instructions</h2>
          <ul>
            <li>
              <strong>Recommender Weights:</strong> Adjust how much each component
              (sentiment, content-based, collaborative) contributes to final recommendations.
            </li>
            <li>
              <strong>Retrain Model:</strong> Retrain the sentiment classification model
              with updated training data.
            </li>
            <li>
              <strong>Refresh Recommender:</strong> Re-fit the recommender system with
              the latest reviews and items data.
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}

export default Admin;

