"""Convolutional Neural Network for Image Classification."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score


class CNNImageClassifier:
    """CNN for image classification tasks."""
    
    def __init__(self, input_shape=(28, 28, 1), num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = self._build_model()
    
    def _build_model(self):
        model = keras.Sequential([
            layers.Input(shape=self.input_shape),
            
            # Conv Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model
    
    def train(self, X_train, y_train, epochs=20, batch_size=64, validation_split=0.2):
        X_train = X_train.astype('float32') / 255.0
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0
        )
        return self
    
    def predict(self, X):
        X = X.astype('float32') / 255.0
        predictions = self.model.predict(X, verbose=0)
        return np.argmax(predictions, axis=1)
    
    def evaluate(self, X_test, y_test):
        X_test = X_test.astype('float32') / 255.0
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
        return {'accuracy': test_acc, 'loss': test_loss}


def demo():
    print("=" * 60)
    print("CNN IMAGE CLASSIFIER - MNIST Dataset")
    print("=" * 60)
    
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)
    
    # Use subset for faster demo
    X_train = X_train[:10000]
    y_train = y_train[:10000]
    
    cnn = CNNImageClassifier(input_shape=(28, 28, 1), num_classes=10)
    cnn.train(X_train, y_train, epochs=10, batch_size=64)
    metrics = cnn.evaluate(X_test, y_test)
    
    print(f"\nTest Accuracy: {metrics['accuracy']:.4f}")
    print(f"Test Loss: {metrics['loss']:.4f}")
    
    return cnn


if __name__ == '__main__':
    demo()
