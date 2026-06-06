"""Logistic Regression Classifier."""

import numpy as np
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler


class LogisticRegressionClassifier:
    """Logistic Regression with regularization options."""
    
    def __init__(self, C=1.0, penalty='l2', random_state=42):
        self.model = SklearnLR(C=C, penalty=penalty, random_state=random_state, max_iter=1000)
        self.scaler = StandardScaler()
    
    def train(self, X_train, y_train):
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        return self
    
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def evaluate(self, X_test, y_test, class_names=None):
        y_pred = self.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'report': classification_report(y_test, y_pred, target_names=class_names)
        }


def demo():
    print("=" * 60)
    print("LOGISTIC REGRESSION - Breast Cancer Dataset")
    print("=" * 60)
    
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.3, random_state=42
    )
    
    clf = LogisticRegressionClassifier(C=1.0)
    clf.train(X_train, y_train)
    metrics = clf.evaluate(X_test, y_test, data.target_names)
    
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"\n{metrics['report']}")


if __name__ == '__main__':
    demo()
