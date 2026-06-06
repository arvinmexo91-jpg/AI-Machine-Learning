"""Linear Regression Implementation."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.datasets import make_regression


class LinearRegressionModel:
    """Simple and Multiple Linear Regression."""
    
    def __init__(self):
        self.model = LinearRegression()
    
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }
    
    def get_coefficients(self, feature_names=None):
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(len(self.model.coef_))]
        return {
            'intercept': self.model.intercept_,
            'coefficients': dict(zip(feature_names, self.model.coef_))
        }


def demo():
    print("=" * 60)
    print("LINEAR REGRESSION - Synthetic Dataset")
    print("=" * 60)
    
    X, y = make_regression(n_samples=1000, n_features=5, noise=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model = LinearRegressionModel()
    model.train(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)
    
    print(f"\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key.upper()}: {value:.4f}")
    
    return model


if __name__ == '__main__':
    demo()
