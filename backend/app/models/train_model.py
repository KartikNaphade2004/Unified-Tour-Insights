"""
Training script for sentiment classification model.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import tensorflow.keras as keras
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from app.preprocessing.text_preprocessor import TextPreprocessor, Tokenizer
from app.models.embeddings import EmbeddingLoader
from app.models.cnn_model import build_cnn_model, compile_model, train_model, evaluate_model


def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset."""
    df = pd.read_csv(filepath)
    required_columns = ['review_text', 'sentiment']
    assert all(col in df.columns for col in required_columns), \
        f"Dataset must contain columns: {required_columns}"
    return df


def prepare_data(df: pd.DataFrame, 
                preprocessor: TextPreprocessor,
                tokenizer: Tokenizer,
                label_encoder: LabelEncoder) -> tuple:
    """Preprocess and tokenize data."""
    # Preprocess texts
    print("Preprocessing texts...")
    texts = preprocessor.preprocess_batch(df['review_text'].tolist())
    
    # Fit tokenizer if not already fitted
    if tokenizer.vocab_size == 0:
        print("Fitting tokenizer...")
        tokenizer.fit_on_texts(texts)
    
    # Convert to sequences
    print("Converting to sequences...")
    sequences = tokenizer.texts_to_sequences(texts)
    X = np.array(tokenizer.pad_sequences(sequences))
    
    # Encode labels
    y = label_encoder.transform(df['sentiment'].tolist())
    y_categorical = keras.utils.to_categorical(y, num_classes=len(label_encoder.classes_))
    
    return X, y_categorical, y


def main():
    parser = argparse.ArgumentParser(description='Train sentiment classification model')
    parser.add_argument('--data', type=str, default='data/train.csv',
                       help='Path to training data CSV')
    parser.add_argument('--embeddings', type=str, default='models/embeddings/glove.6B.100d.txt',
                       help='Path to GloVe embeddings')
    parser.add_argument('--model_dir', type=str, default='models/sentiment_model',
                       help='Directory to save model')
    parser.add_argument('--embedding_dim', type=int, default=100,
                       help='Embedding dimension')
    parser.add_argument('--max_length', type=int, default=200,
                       help='Maximum sequence length')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Maximum epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--cv', type=int, default=0,
                       help='Number of folds for cross-validation (0 to skip)')
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data from {args.data}...")
    df = load_data(args.data)
    print(f"Loaded {len(df)} samples")
    print(f"Sentiment distribution:\n{df['sentiment'].value_counts()}")
    
    # Initialize components
    preprocessor = TextPreprocessor(
        remove_domain_stopwords=False,
        remove_generic_stopwords=False,
        max_length=args.max_length
    )
    
    tokenizer = Tokenizer(max_length=args.max_length)
    
    label_encoder = LabelEncoder()
    label_encoder.fit(df['sentiment'].unique())
    num_classes = len(label_encoder.classes_)
    print(f"Classes: {label_encoder.classes_}")
    
    # Load embeddings
    embedding_loader = EmbeddingLoader(embedding_dim=args.embedding_dim)
    if os.path.exists(args.embeddings):
        embedding_loader.load_glove(args.embeddings)
    else:
        print(f"Warning: Embeddings file not found at {args.embeddings}")
        print("Model will use randomly initialized embeddings.")
    
    # Prepare data
    X, y_categorical, y = prepare_data(df, preprocessor, tokenizer, label_encoder)
    
    # Create embedding matrix
    if embedding_loader.embeddings_index:
        print("Creating embedding matrix...")
        embedding_matrix = embedding_loader.create_embedding_matrix(
            tokenizer.word_index,
            tokenizer.vocab_size,
            oov_strategy='random'
        )
        embedding_loader.save_embedding_matrix(
            embedding_matrix,
            os.path.join(args.model_dir, 'embedding_matrix.npy')
        )
    else:
        embedding_matrix = None
    
    # Cross-validation or single train/val split
    if args.cv > 0:
        print(f"\nPerforming {args.cv}-fold cross-validation...")
        skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=42)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\nFold {fold + 1}/{args.cv}")
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y_categorical[train_idx], y_categorical[val_idx]
            
            # Build model
            model = build_cnn_model(
                vocab_size=tokenizer.vocab_size,
                embedding_dim=args.embedding_dim,
                embedding_matrix=embedding_matrix,
                max_length=args.max_length,
                num_classes=num_classes
            )
            model = compile_model(model, args.learning_rate, num_classes)
            
            # Compute class weights
            class_weights = compute_class_weight(
                'balanced',
                classes=np.unique(y[train_idx]),
                y=y[train_idx]
            )
            class_weights_dict = dict(enumerate(class_weights))
            
            # Train
            model = train_model(
                model, X_train, y_train, X_val, y_val,
                batch_size=args.batch_size,
                epochs=args.epochs,
                model_dir=os.path.join(args.model_dir, f'fold_{fold + 1}'),
                class_weights=class_weights_dict
            )
            
            # Evaluate
            metrics = evaluate_model(model, X_val, y_val)
            cv_scores.append(metrics['accuracy'])
            print(f"Fold {fold + 1} Accuracy: {metrics['accuracy']:.4f}")
        
        print(f"\nCross-validation results:")
        print(f"Mean Accuracy: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")
    else:
        # Single train/val/test split
        print("\nSplitting data...")
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y_categorical, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=np.argmax(y_temp, axis=1)
        )
        
        print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Build model
        print("\nBuilding model...")
        model = build_cnn_model(
            vocab_size=tokenizer.vocab_size,
            embedding_dim=args.embedding_dim,
            embedding_matrix=embedding_matrix,
            max_length=args.max_length,
            num_classes=num_classes
        )
        model = compile_model(model, args.learning_rate, num_classes)
        
        print(f"Model parameters: {model.count_params():,}")
        
        # Compute class weights
        y_train_labels = np.argmax(y_train, axis=1)
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_train_labels),
            y=y_train_labels
        )
        class_weights_dict = dict(enumerate(class_weights))
        print(f"Class weights: {class_weights_dict}")
        
        # Train
        print("\nTraining model...")
        model = train_model(
            model, X_train, y_train, X_val, y_val,
            batch_size=args.batch_size,
            epochs=args.epochs,
            model_dir=args.model_dir,
            class_weights=class_weights_dict
        )
        
        # Evaluate on test set
        print("\nEvaluating on test set...")
        metrics = evaluate_model(model, X_test, y_test)
        
        print("\nTest Set Metrics:")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
        print(f"Recall (weighted): {metrics['recall_weighted']:.4f}")
        print(f"F1 (weighted): {metrics['f1_weighted']:.4f}")
        print(f"F1 (macro): {metrics['f1_macro']:.4f}")
        print(f"\nConfusion Matrix:\n{np.array(metrics['confusion_matrix'])}")
    
    # Save tokenizer and preprocessor
    print("\nSaving tokenizer and preprocessor...")
    os.makedirs(args.model_dir, exist_ok=True)
    tokenizer.save(os.path.join(args.model_dir, 'tokenizer.pkl'))
    preprocessor.save(os.path.join(args.model_dir, 'preprocessor.pkl'))
    
    # Save label encoder
    import pickle
    with open(os.path.join(args.model_dir, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print(f"\nModel training complete! Model saved to {args.model_dir}")


if __name__ == '__main__':
    main()

