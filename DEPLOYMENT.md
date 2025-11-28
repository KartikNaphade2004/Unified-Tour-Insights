# Deployment Guide

This guide covers deploying the Tourist Reviews system to various platforms.

## Prerequisites

- Docker and Docker Compose installed
- GloVe embeddings file (download from https://nlp.stanford.edu/projects/glove/)
- Python 3.9+ (for local development)
- Node.js 16+ (for local frontend development)

## Local Development Setup

### 1. Download GloVe Embeddings

Download GloVe embeddings (100d recommended):
```bash
wget http://nlp.stanford.edu/data/glove.6B.100d.txt
mkdir -p models/embeddings
mv glove.6B.100d.txt models/embeddings/
```

### 2. Prepare Data

Place your training data in `data/train.csv` with columns:
- `review_text`: The review text
- `sentiment`: Sentiment label (positive/neutral/negative)

Sample items and reviews are provided in `data/sample_items.csv` and `data/sample_reviews.csv`.

### 3. Train the Model

```bash
cd backend
python -m app.models.train_model \
  --data ../data/train.csv \
  --embeddings ../models/embeddings/glove.6B.100d.txt \
  --epochs 30 \
  --batch_size 64
```

### 4. Initialize Recommender

Copy sample data to data directory:
```bash
cp data/sample_items.csv data/items.csv
cp data/sample_reviews.csv data/reviews.csv
```

The recommender will be automatically initialized when the API starts.

## Docker Deployment

### Using Docker Compose (Recommended)

1. Ensure GloVe embeddings are in `models/embeddings/glove.6B.100d.txt`
2. Ensure trained model exists in `models/sentiment_model/`
3. Run:

```bash
docker-compose up --build
```

The backend will be available at `http://localhost:8000`
The frontend will be available at `http://localhost:3000`

### Individual Docker Containers

#### Backend

```bash
cd backend
docker build -t tourist-reviews-backend .
docker run -p 8000:8000 \
  -v $(pwd)/../models:/app/models \
  -v $(pwd)/../data:/app/data \
  tourist-reviews-backend
```

#### Frontend

```bash
cd frontend
docker build -t tourist-reviews-frontend .
docker run -p 3000:80 tourist-reviews-frontend
```

## Cloud Deployment

### Railway (Backend)

1. Install Railway CLI: `npm i -g @railway/cli`
2. Login: `railway login`
3. Initialize project: `railway init`
4. Set environment variables if needed
5. Deploy: `railway up`

### Vercel (Frontend)

1. Install Vercel CLI: `npm i -g vercel`
2. Navigate to frontend directory: `cd frontend`
3. Deploy: `vercel`
4. Set environment variable `REACT_APP_API_URL` to your backend URL

### Heroku (Backend)

1. Install Heroku CLI
2. Create app: `heroku create tourist-reviews-api`
3. Set buildpacks:
   ```bash
   heroku buildpacks:add heroku/python
   ```
4. Deploy: `git push heroku main`

### Single Server Deployment (DigitalOcean, AWS EC2, etc.)

1. Set up a VM (Ubuntu 20.04+ recommended)
2. Install Docker and Docker Compose
3. Clone repository
4. Follow Docker Compose instructions above
5. Set up reverse proxy (nginx) for production:

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:3000;
    }

    location /api {
        proxy_pass http://localhost:8000;
    }
}
```

6. Set up SSL with Let's Encrypt:
```bash
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d your-domain.com
```

## Environment Variables

### Backend

- `PYTHONUNBUFFERED=1` (recommended for Docker)

### Frontend

- `REACT_APP_API_URL`: Backend API URL (default: http://localhost:8000)

## Post-Deployment

1. **Train Model**: Ensure model is trained before first use
2. **Initialize Data**: Copy sample data or import your own
3. **Refresh Recommender**: Use admin panel to refresh recommender with data
4. **Monitor**: Check health endpoint at `/health`

## Troubleshooting

### Model Not Found

- Ensure model is trained: `python -m app.models.train_model`
- Check model directory: `models/sentiment_model/best_model.h5`

### Embeddings Not Found

- Download GloVe embeddings to `models/embeddings/glove.6B.100d.txt`
- Or use randomly initialized embeddings (lower accuracy)

### Recommender Errors

- Ensure `data/items.csv` and `data/reviews.csv` exist
- Use admin panel to refresh recommender
- Check that reviews have `sentiment_prob_positive` column

### CORS Issues

- Update `allow_origins` in `backend/app/main.py` for production
- Set frontend URL in CORS configuration

## Scaling

For production scaling:

1. **Backend**: Use multiple workers with gunicorn:
   ```bash
   gunicorn -w 4 -k uvicorn.workers.UvicornWorker app.main:app
   ```

2. **Database**: Replace CSV storage with PostgreSQL/MySQL
3. **Caching**: Add Redis for recommendation caching
4. **Load Balancer**: Use nginx or cloud load balancer

## Security Considerations

1. **API Keys**: Store in environment variables
2. **CORS**: Restrict origins in production
3. **Rate Limiting**: Add rate limiting middleware
4. **Authentication**: Add JWT authentication for admin endpoints
5. **HTTPS**: Always use HTTPS in production

