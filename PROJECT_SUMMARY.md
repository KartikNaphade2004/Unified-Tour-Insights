# Project Summary

## Tourist Reviews — Sentiment Analysis + Hybrid Recommendation System

A complete end-to-end system that ingests tourist reviews, performs sentiment analysis using a 1D-CNN model, and provides personalized recommendations using a hybrid approach.

## Implementation Status

✅ **All core components implemented**

### Completed Components

1. **Preprocessing Pipeline** (`backend/app/preprocessing/`)
   - Text normalization (lowercase, HTML removal, URL/email removal)
   - Contraction expansion
   - Character normalization (repeated chars, digits → <NUM>)
   - Domain-specific stopwords handling
   - Tokenization with padding/truncation
   - Save/load functionality

2. **Embeddings** (`backend/app/models/embeddings.py`)
   - GloVe embedding loader
   - Word2Vec support
   - Embedding matrix creation with OOV handling
   - Save/load embedding matrices

3. **1D-CNN Model** (`backend/app/models/cnn_model.py`)
   - Multi-kernel CNN architecture (3, 4, 5)
   - Embedding layer with pretrained weights
   - Dropout regularization
   - Training with callbacks (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau)
   - Evaluation metrics (accuracy, precision, recall, F1)
   - Cross-validation support

4. **Training Script** (`backend/app/models/train_model.py`)
   - Command-line interface
   - Data loading and preprocessing
   - Model training with class weights
   - K-fold cross-validation option
   - Model saving with tokenizer and preprocessor

5. **Hybrid Recommender** (`backend/app/recommender/hybrid_recommender.py`)
   - Sentiment-based scoring
   - Content-based filtering (TF-IDF)
   - Collaborative filtering (ALS)
   - Weighted ensemble
   - Explainability features
   - Save/load functionality

6. **FastAPI Backend** (`backend/app/`)
   - `/api/predict_sentiment` - Sentiment prediction
   - `/api/reviews` - Add/get reviews
   - `/api/recommendations` - Get recommendations
   - `/api/analytics/destination/{id}` - Destination analytics
   - `/api/admin/retrain` - Retrain model
   - `/api/admin/config` - Configure recommender weights
   - `/api/admin/refresh_recommender` - Refresh recommender

7. **React Frontend** (`frontend/src/`)
   - Home page: Sentiment checker, review submission, recommendations
   - Destination page: Analytics, charts, reviews
   - Dashboard: Business analytics, user recommendations
   - Admin panel: Model retraining, config management
   - Responsive design with Recharts visualizations

8. **Docker Configuration**
   - Backend Dockerfile
   - Frontend Dockerfile (multi-stage with nginx)
   - docker-compose.yml for orchestration
   - Nginx configuration for frontend

9. **Tests** (`tests/`)
   - Preprocessing tests
   - Model tests
   - Recommender tests
   - API endpoint tests

10. **Documentation**
    - README.md - Main documentation
    - QUICKSTART.md - Quick setup guide
    - DEPLOYMENT.md - Deployment instructions
    - Sample datasets provided

## Key Features

- **High Accuracy**: Target ~96%+ with proper preprocessing and GloVe embeddings
- **Hybrid Recommendations**: Combines sentiment, content, and collaborative filtering
- **Real-time Inference**: Fast API for sentiment prediction
- **Analytics Dashboard**: Visualizations and insights
- **Admin Tools**: Model retraining and configuration
- **Dockerized**: Easy deployment

## Architecture

```
User → React Frontend → FastAPI Backend → ML Models
                              ↓
                    Sentiment Predictor
                    Hybrid Recommender
                    Analytics Engine
```

## Data Flow

1. **Training**: CSV → Preprocessing → Tokenization → CNN Training → Model Save
2. **Inference**: Review Text → Preprocessing → Tokenization → Model → Sentiment
3. **Recommendation**: User/Item → Sentiment Scores + Content + Collaborative → Ensemble → Rankings

## Model Architecture

- **Input**: Tokenized sequences (max_length=200)
- **Embedding**: Pretrained GloVe (100d) or random initialization
- **CNN**: 3 parallel 1D convolutions (kernel sizes 3, 4, 5)
- **Pooling**: Global max pooling per kernel
- **Dense**: 128 units with dropout (0.5)
- **Output**: Softmax (3 classes: positive/neutral/negative)

## Recommender Components

1. **Sentiment Score**: Weighted average of positive sentiment probabilities
2. **Content Similarity**: TF-IDF cosine similarity to user profile
3. **Collaborative Score**: ALS matrix factorization on user-item interactions
4. **Final Score**: Weighted ensemble (default: 0.5, 0.3, 0.2)

## Next Steps for Production

1. **Database**: Replace CSV storage with PostgreSQL
2. **Authentication**: Add JWT for admin endpoints
3. **Caching**: Redis for recommendations
4. **Monitoring**: Logging and metrics
5. **Scaling**: Multiple workers, load balancing
6. **Data Pipeline**: Automated retraining pipeline

## Performance Targets

- **Sentiment Accuracy**: 96%+ (with GloVe embeddings)
- **API Latency**: <100ms for sentiment prediction
- **Recommendation Latency**: <500ms for top-10 recommendations

## File Structure

```
.
├── backend/                 # FastAPI application
│   ├── app/
│   │   ├── api/            # API endpoints
│   │   ├── models/         # ML models
│   │   ├── preprocessing/  # Text preprocessing
│   │   ├── recommender/    # Recommendation system
│   │   └── main.py         # FastAPI app
│   └── requirements.txt
├── frontend/               # React application
│   ├── src/
│   │   ├── pages/          # Page components
│   │   └── api.js          # API client
│   └── package.json
├── models/                 # Saved models
├── data/                   # Datasets
├── tests/                  # Unit tests
└── docker-compose.yml      # Docker orchestration
```

## Usage

See QUICKSTART.md for detailed setup instructions.

Basic workflow:
1. Download GloVe embeddings
2. Setup data files
3. Train model
4. Run with Docker
5. Access frontend and API

## License

MIT

