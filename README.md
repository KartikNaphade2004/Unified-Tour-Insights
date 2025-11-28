# Tourist Reviews — Sentiment Analysis + Hybrid Recommendation System

A complete end-to-end system for analyzing tourist reviews, predicting sentiment, and providing personalized destination recommendations using a hybrid recommendation approach.

## Features

- **Sentiment Analysis**: 1D-CNN model trained on millions of tourist reviews for robust polarity detection
- **Hybrid Recommendation**: Sentiment‑weighted + content‑based + collaborative filtering ensemble
- **REST API**: FastAPI backend with endpoints for inference, reviews, analytics, and admin operations
- **Dashboard**: React-based frontend with tourist view, destination analytics, business dashboard, and admin panel
- **Data-First**: Works directly on CSV datasets (no DB required) with clear training and serving pipelines
- **Dockerized**: Optional Docker Compose for running backend + frontend together

## Tech Stack

- **Backend**
  - Language: **Python 3.11**
  - Web framework: **FastAPI**
  - ML / NLP: **TensorFlow / Keras**, **scikit-learn**, **NLTK**, **pandas**, **NumPy**
  - Recommender: **implicit** (ALS matrix factorization), TF‑IDF (scikit-learn)
  - Serving: **uvicorn**

- **Frontend**
  - **React** (Create React App)
  - **React Router** for routing
  - **Recharts** for data visualization
  - Handcrafted CSS for a light, premium look

- **Data & Artifacts**
  - `data/` for CSVs (`processed_rev.csv`, `train.csv`, `reviews.csv`, `items.csv`)
  - `models/sentiment_model/` for trained CNN, tokenizer, preprocessor, and label encoder

- **Tooling**
  - **pytest** for tests
  - **Docker / docker-compose** for containerized deployment

## Project Structure

```
.
├── backend/              # FastAPI backend
│   ├── app/
│   │   ├── api/         # API endpoints
│   │   ├── models/      # ML models and training
│   │   ├── preprocessing/ # Text preprocessing
│   │   ├── recommender/  # Recommendation system
│   │   └── main.py      # FastAPI app
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/            # React frontend
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   └── App.js
│   ├── package.json
│   └── Dockerfile
├── models/              # Saved models and tokenizers
├── data/                # Sample datasets
├── tests/               # Unit tests
├── docker-compose.yml
└── README.md

```

## Quick Start

**For detailed setup instructions, see [QUICKSTART.md](QUICKSTART.md)**

### Prerequisites

- Docker and Docker Compose
- Python 3.9+ (for local development)
- Node.js 16+ (for local frontend development)

### Using Docker (Recommended)

1. Clone the repository
2. Download GloVe embeddings (100d) and place in `models/embeddings/glove.6B.100d.txt`
   ```bash
   wget http://nlp.stanford.edu/data/glove.6B.100d.txt -O models/embeddings/glove.6B.100d.txt
   ```
3. Setup data files:
   ```bash
   python setup_data.py
   ```
4. Train the model (see Training section below)
5. Run:
```bash
docker-compose up --build
```

The backend will be available at `http://localhost:8000`
The frontend will be available at `http://localhost:3000`

### Local Development

#### Backend

```bash
cd backend
pip install -r requirements.txt
python -m app.main
```

#### Frontend

```bash
cd frontend
npm install
npm start
```

## Training the Model

1. Prepare your dataset in CSV format with columns: `review_text`, `sentiment` (positive/neutral/negative)
2. Place it in `data/train.csv`
3. Run training:

```bash
cd backend
python -m app.models.train_model
```

The model will be saved in `models/sentiment_model/`

## End-to-End Flow

1. **Raw data → CSVs for training & serving**
   - Place your large processed reviews as `data/processed_rev.csv` and city-level sentiment summaries as
     `data/ranked_city_sentiment.csv` / `data/city_sentiment_summary.csv`.
   - Run:
     ```bash
     python scripts/prepare_data.py
     ```
   - This generates:
     - `data/train.csv` – columns: `review_text`, `sentiment`
     - `data/reviews.csv` – `id`, `user_id`, `item_id`, `text`, `rating`, `sentiment`, `sentiment_prob_positive`, `created_at`
     - `data/items.csv` – `item_id`, `name`, `description`, `location`, `tags`

2. **Train the 1D-CNN sentiment model**
   - `backend/app/models/train_model.py`:
     - Cleans text with `TextPreprocessor` (lowercasing, decontracting, removing URLs/PII, etc.).
     - Builds a vocabulary with `Tokenizer` and pads sequences.
     - Trains a multi-kernel 1D-CNN (kernel sizes 3, 4, 5) with dropout and early stopping.
     - Saves `best_model.h5`, `final_model.h5`, `tokenizer.pkl`, `preprocessor.pkl`, `label_encoder.pkl`, and `history.json`.

3. **Serve predictions via FastAPI**
   - `SentimentPredictor` loads the artifacts and exposes `predict(text)`.
   - `POST /api/predict_sentiment` uses this predictor to return label, probabilities, and confidence.

4. **Hybrid recommendations**
   - `HybridRecommender` consumes `../data/items.csv` and `../data/reviews.csv`:
     - Computes a **sentiment score** per destination from `sentiment_prob_positive`.
     - Builds TF‑IDF vectors from `description` + `tags` for **content similarity**.
     - Builds a user–item matrix and trains an implicit **ALS** model for collaborative filtering.
   - `GET /api/recommendations` combines these three components into a single score using configurable weights.

5. **Web frontend**
   - React app talks to the FastAPI backend to power:
     - Home (tourist view + live sentiment checker + review submission)
     - Destination analytics
     - Business Dashboard
     - Admin / tuning panel

## API Endpoints

- `POST /api/predict_sentiment` - Predict sentiment for a review
- `POST /api/reviews` - Add a new review
- `GET /api/recommendations?user_id={id}&top_k={k}` - Get recommendations
- `GET /api/analytics/destination/{id}` - Get destination analytics
- `POST /api/admin/retrain` - Retrain the sentiment model (long-running)
- `GET /api/admin/config` - Get current recommender weights
- `PUT /api/admin/config` - Update recommender weights
- `POST /api/admin/refresh_recommender` - Refit recommender using latest `items.csv` and `reviews.csv`

## Features in Detail

### Sentiment Analysis (1D-CNN)

- **Model**
  - Embedding layer (optionally with GloVe) followed by three Conv1D layers with kernel sizes 3, 4, 5.
  - Each conv branch is globally max-pooled, concatenated, and passed through dense + dropout layers.
  - Final softmax layer outputs probabilities for three classes: `negative`, `neutral`, `positive`.
- **Training**
  - Loss: `categorical_crossentropy`.
  - Optimizer: Adam with learning rate scheduling (`ReduceLROnPlateau`).
  - Callbacks: `ModelCheckpoint` (best validation accuracy), `EarlyStopping`, training history saved to JSON.

### Hybrid Recommendation Engine

- **Inputs**
  - Items from `data/items.csv` with descriptive metadata.
  - User interactions from `data/reviews.csv` with sentiment-derived scores and ratings.
- **Components**
  - **Sentiment score:** aggregating `sentiment_prob_positive` per item.
  - **Content-based similarity:** TF‑IDF on descriptions/tags + cosine similarity between destination vectors and a user's liked destinations.
  - **Collaborative filtering:** implicit ALS over the user–item matrix (rating / presence as signal).
- **Ensemble**
  - Final score = `w_sentiment * sentiment + w_content * content + w_collab * collaborative`.
  - Default weights: 0.5 / 0.3 / 0.2; adjustable via Admin or API.
  - Explanations attached to each recommendation (“Highly positive reviews”, “Matches your preferences”, “Liked by similar travelers”).

### Frontend Views

- **Home (Tourist View)**
  - Branding section describing the twin goals: trustworthy recommendations for tourists and actionable insights for businesses.
  - **Live sentiment checker** backed by `/api/predict_sentiment`.
  - **Submit review** form posting to `/api/reviews`; new reviews immediately feed into analytics/recommender after refresh.
  - **Top recommendations** section using `/api/recommendations` (no user_id) to show global best destinations.

- **Destination Analytics**
  - Shows: total reviews, average sentiment, average rating.
  - Visualizations: sentiment distribution (pie chart), recent sentiment & review volume trends (bar chart), top keywords.
  - Lists recent reviews with sentiment badges and rating chips.

- **Business Dashboard**
  - “Personalized Recommendations for a Guest” section: enter a `user_id` to see where the hybrid engine would send them next.
  - Detailed table showing overall score, sentiment/content/collaborative components, explanation, and link to destination analytics.

- **Admin & Tuning**
  - Sliders for sentiment/content/collaborative weights with live sum display.
  - Controls to trigger model retraining and recommender refresh from the UI.

## Configuration

Recommender weights can be configured via admin panel or API:
- Default: [0.5 sentiment, 0.3 content-based, 0.2 collaborative]

## Testing

```bash
pytest tests/
```

## Deployment

See `DEPLOYMENT.md` for detailed deployment instructions to cloud providers.

## License

MIT

