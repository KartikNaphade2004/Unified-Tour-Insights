# Quick Start Guide

Get the Tourist Reviews system up and running in minutes!

## Step 1: Download GloVe Embeddings

```bash
# Create embeddings directory
mkdir -p models/embeddings

# Download GloVe 100d embeddings (recommended)
wget http://nlp.stanford.edu/data/glove.6B.100d.txt -O models/embeddings/glove.6B.100d.txt
```

**Note**: The file is ~350MB. For faster setup, you can skip this and use randomly initialized embeddings (lower accuracy).

## Step 2: Setup Data

```bash
# Initialize data files from samples
python setup_data.py
```

This creates `data/items.csv` and `data/reviews.csv` from the sample files.

## Step 3: Train the Model

```bash
cd backend
python -m app.models.train_model \
  --data ../data/train.csv \
  --embeddings ../models/embeddings/glove.6B.100d.txt \
  --epochs 20 \
  --batch_size 64
```

**Expected time**: 10-30 minutes depending on your hardware.

**Target accuracy**: ~96%+ with proper preprocessing and embeddings.

## Step 4: Run with Docker

```bash
# Build and start services
docker-compose up --build
```

Access:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

## Step 5: Test the System

1. **Check Sentiment**: Go to http://localhost:3000 and try the sentiment checker
2. **Add Review**: Submit a review for a destination
3. **View Analytics**: Click on a destination to see analytics
4. **Get Recommendations**: Use the dashboard to get personalized recommendations

## Troubleshooting

### Model Not Found
If you see "Model not found" errors:
- Ensure you completed Step 3 (training)
- Check that `models/sentiment_model/best_model.h5` exists

### Embeddings Not Found
If embeddings file is missing:
- The model will use randomly initialized embeddings
- Accuracy will be lower (~85-90% instead of 96%+)
- You can still use the system, but retrain with embeddings for better results

### Recommender Errors
If recommendations don't work:
- Ensure `data/items.csv` and `data/reviews.csv` exist
- Go to Admin panel and click "Refresh Recommender"

## Next Steps

- Add your own training data to `data/train.csv`
- Customize recommender weights in Admin panel
- Deploy to production (see DEPLOYMENT.md)

## Tips for High Accuracy (~96%+)

1. **Use GloVe embeddings**: Pretrained embeddings significantly improve accuracy
2. **Quality training data**: Ensure balanced classes and clean text
3. **Hyperparameter tuning**: Try different learning rates, filter sizes
4. **Data augmentation**: Add more training examples for minority classes
5. **Ensemble models**: Combine multiple CNN variants for marginal gains

## Sample API Calls

```bash
# Predict sentiment
curl -X POST http://localhost:8000/api/predict_sentiment \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Amazing place with great service!"}'

# Add review
curl -X POST http://localhost:8000/api/reviews \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user1",
    "item_id": "dest1",
    "text": "Loved it!",
    "rating": 5.0
  }'

# Get recommendations
curl "http://localhost:8000/api/recommendations?user_id=user1&top_k=5"
```

Enjoy your Tourist Reviews system! 🎉

