"""Polynomial Regression for non-linear relationships."""

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


class PolynomialRegressionModel:
    """Polynomial Regression with configurable degree."""
    
    def __init__(self, degree=2):
        self.degree = degree
        self.model = make_pipeline(
            PolynomialFeatures(degree=degree, include_bias=False),
            LinearRegression()
        )
    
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
            'r2': r2_score(y_test, y_pred)
        }


def demo():
    print("=" * 60)
    print("POLYNOMIAL REGRESSION - Non-linear Data")
    print("=" * 60)
    
    np.random.seed(42)
    X = np.sort(np.random.uniform(-3, 3, 200)).reshape(-1, 1)
    y = 0.5 * X.ravel() ** 3 - 2 * X.ravel() ** 2 + X.ravel() + np.random.normal(0, 1, 200)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    for degree in [1, 2, 3, 4]:
        model = PolynomialRegressionModel(degree=degree)
        model.train(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)
        print(f"\nDegree {degree}: R² = {metrics['r2']:.4f}, RMSE = {metrics['rmse']:.4f}")


if __name__ == '__main__':
    demo()
