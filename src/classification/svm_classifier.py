"""Support Vector Machine (SVM) Classifier."""

import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler


class SVMClassifier:
    """SVM Classifier with multiple kernel support."""
    
    def __init__(self, kernel='rbf', C=1.0, random_state=42):
        self.model = SVC(kernel=kernel, C=C, random_state=random_state)
        self.scaler = StandardScaler()
    
    def train(self, X_train, y_train):
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        return self
    
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def evaluate(self, X_test, y_test, class_names=None):
        y_pred = self.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'report': classification_report(y_test, y_pred, target_names=class_names)
        }


def demo():
    print("=" * 60)
    print("SVM CLASSIFIER - Iris Dataset")
    print("=" * 60)
    
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.3, random_state=42
    )
    
    for kernel in ['linear', 'rbf', 'poly']:
        clf = SVMClassifier(kernel=kernel)
        clf.train(X_train, y_train)
        metrics = clf.evaluate(X_test, y_test, iris.target_names)
        print(f"\nKernel: {kernel}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")


if __name__ == '__main__':
    demo()
