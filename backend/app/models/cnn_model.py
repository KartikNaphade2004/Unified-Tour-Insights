"""
1D-CNN model for sentiment classification.
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks, optimizers
from typing import Tuple, Optional, Dict
import os
import json


def build_cnn_model(vocab_size: int,
                    embedding_dim: int,
                    embedding_matrix: Optional[np.ndarray] = None,
                    max_length: int = 200,
                    num_filters: int = 128,
                    kernel_sizes: Tuple[int, ...] = (3, 4, 5),
                    dropout_rate: float = 0.5,
                    num_classes: int = 3,
                    trainable_embeddings: bool = False) -> models.Model:
    """
    Build 1D-CNN model for sentiment classification.
    
    Args:
        vocab_size: Vocabulary size
        embedding_dim: Embedding dimension
        embedding_matrix: Pretrained embedding matrix (optional)
        max_length: Maximum sequence length
        num_filters: Number of filters per kernel size
        kernel_sizes: Tuple of kernel sizes for multi-kernel CNN
        dropout_rate: Dropout rate
        num_classes: Number of sentiment classes
        trainable_embeddings: Whether embeddings are trainable
        
    Returns:
        Compiled Keras model
    """
    # Input layer
    input_layer = layers.Input(shape=(max_length,), name='input')
    
    # Embedding layer
    if embedding_matrix is not None:
        embedding_layer = layers.Embedding(
            vocab_size,
            embedding_dim,
            weights=[embedding_matrix],
            input_length=max_length,
            trainable=trainable_embeddings,
            name='embedding'
        )
    else:
        embedding_layer = layers.Embedding(
            vocab_size,
            embedding_dim,
            input_length=max_length,
            trainable=True,
            name='embedding'
        )
    
    embedded = embedding_layer(input_layer)
    
    # Multi-kernel 1D-CNN
    conv_outputs = []
    for kernel_size in kernel_sizes:
        conv = layers.Conv1D(
            filters=num_filters,
            kernel_size=kernel_size,
            activation='relu',
            name=f'conv1d_{kernel_size}'
        )(embedded)
        pool = layers.GlobalMaxPooling1D(name=f'pool_{kernel_size}')(conv)
        conv_outputs.append(pool)
    
    # Concatenate all kernel outputs
    if len(conv_outputs) > 1:
        concatenated = layers.Concatenate(name='concatenate')(conv_outputs)
    else:
        concatenated = conv_outputs[0]
    
    # Dropout
    dropout1 = layers.Dropout(dropout_rate, name='dropout1')(concatenated)
    
    # Dense layers
    dense1 = layers.Dense(128, activation='relu', name='dense1')(dropout1)
    dropout2 = layers.Dropout(dropout_rate, name='dropout2')(dense1)
    
    # Output layer
    if num_classes == 2:
        output_layer = layers.Dense(1, activation='sigmoid', name='output')(dropout2)
    else:
        output_layer = layers.Dense(num_classes, activation='softmax', name='output')(dropout2)
    
    model = models.Model(inputs=input_layer, outputs=output_layer, name='sentiment_cnn')
    
    return model


def compile_model(model: models.Model,
                 learning_rate: float = 1e-3,
                 num_classes: int = 3) -> models.Model:
    """
    Compile model with optimizer and loss.
    
    Args:
        model: Keras model
        learning_rate: Learning rate
        num_classes: Number of classes
        
    Returns:
        Compiled model
    """
    optimizer = optimizers.Adam(learning_rate=learning_rate)
    
    if num_classes == 2:
        loss = 'binary_crossentropy'
        metrics = ['accuracy']
    else:
        loss = 'categorical_crossentropy'
        metrics = ['accuracy']
    
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model


def train_model(model: models.Model,
               X_train: np.ndarray,
               y_train: np.ndarray,
               X_val: np.ndarray,
               y_val: np.ndarray,
               batch_size: int = 64,
               epochs: int = 30,
               model_dir: str = 'models/sentiment_model',
               class_weights: Optional[Dict[int, float]] = None) -> models.Model:
    """
    Train the CNN model.
    
    Args:
        model: Compiled Keras model
        X_train: Training sequences
        y_train: Training labels
        X_val: Validation sequences
        y_val: Validation labels
        batch_size: Batch size
        epochs: Maximum epochs
        model_dir: Directory to save model
        class_weights: Class weights for imbalanced data
        
    Returns:
        Trained model
    """
    os.makedirs(model_dir, exist_ok=True)
    
    # Callbacks
    callbacks_list = [
        callbacks.ModelCheckpoint(
            filepath=os.path.join(model_dir, 'best_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks_list,
        class_weight=class_weights,
        verbose=1
    )
    
    # Save final model
    model.save(os.path.join(model_dir, 'final_model.h5'))
    
    # Save training history
    with open(os.path.join(model_dir, 'history.json'), 'w') as f:
        json.dump({k: [float(v) for v in values] 
                  for k, values in history.history.items()}, f)
    
    return model


def evaluate_model(model: models.Model,
                  X_test: np.ndarray,
                  y_test: np.ndarray) -> Dict[str, float]:
    """
    Evaluate model and return metrics.
    
    Args:
        model: Trained model
        X_test: Test sequences
        y_test: Test labels
        
    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    
    # Predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test
    
    # Metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    
    cm = confusion_matrix(y_true, y_pred)
    
    metrics = {
        'accuracy': float(accuracy),
        'precision_weighted': float(precision),
        'recall_weighted': float(recall),
        'f1_weighted': float(f1),
        'precision_macro': float(precision_macro),
        'recall_macro': float(recall_macro),
        'f1_macro': float(f1_macro),
        'confusion_matrix': cm.tolist()
    }
    
    return metrics

