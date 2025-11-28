.PHONY: help setup train run test clean

help:
	@echo "Tourist Reviews - Makefile Commands"
	@echo ""
	@echo "  make setup      - Setup data files from samples"
	@echo "  make train       - Train the sentiment model"
	@echo "  make run         - Run with Docker Compose"
	@echo "  make test        - Run tests"
	@echo "  make clean       - Clean generated files"

setup:
	python setup_data.py

train:
	cd backend && python -m app.models.train_model \
		--data ../data/train.csv \
		--embeddings ../models/embeddings/glove.6B.100d.txt \
		--epochs 20 \
		--batch_size 64

run:
	docker-compose up --build

test:
	pytest tests/ -v

clean:
	find . -type d -name __pycache__ -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "test_tokenizer.pkl" -delete

