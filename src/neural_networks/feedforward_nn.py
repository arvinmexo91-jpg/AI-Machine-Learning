"""Feedforward Neural Network using TensorFlow/Keras."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report


class FeedforwardNN:
    """Multi-layer feedforward neural network."""
    
    def __init__(self, input_dim, hidden_layers=[128, 64, 32], num_classes=2, dropout_rate=0.3):
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.model = self._build_model()
        self.scaler = StandardScaler()
    
    def _build_model(self):
        model = keras.Sequential()
        model.add(layers.Input(shape=(self.input_dim,)))
        
        for units in self.hidden_layers:
            model.add(layers.Dense(units, activation='relu'))
            model.add(layers.BatchNormalization())
            model.add(layers.Dropout(self.dropout_rate))
        
        if self.num_classes == 2:
            model.add(layers.Dense(1, activation='sigmoid'))
            model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        else:
            model.add(layers.Dense(self.num_classes, activation='softmax'))
            model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        return model
    
    def train(self, X_train, y_train, epochs=50, batch_size=32, validation_split=0.2):
        X_scaled = self.scaler.fit_transform(X_train)
        self.history = self.model.fit(
            X_scaled, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0
        )
        return self
    
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled, verbose=0)
        if self.num_classes == 2:
        	return (predictions > 0.5).astype(int).ravel()
        return np.argmax(predictions, axis=1)
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'report': classification_report(y_test, y_pred),
            'history': self.history.history
        }
    
    def summary(self):
        return self.model.summary()


def demo():
    print("=" * 60)
    print("FEEDFORWARD NEURAL NETWORK - Tabular Data")
    print("=" * 60)
    
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=2000, n_features=20, n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    nn = FeedforwardNN(input_dim=20, hidden_layers=[128, 64, 32], num_classes=2)
    nn.train(X_train, y_train, epochs=30, batch_size=32)
    metrics = nn.evaluate(X_test, y_test)
    
    print(f"\nTest Accuracy: {metrics['accuracy']:.4f}")
    
    history = metrics['history']
    print(f"Final Training Loss: {history['loss'][-1]:.4f}")
    print(f"Final Validation Loss: {history['val_loss'][-1]:.4f}")
    
    return nn


if __name__ == '__main__':
    demo()
