"""Unit tests for regression modules."""

import unittest
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from src.regression.linear_regression import LinearRegressionModel
from src.regression.polynomial_regression import PolynomialRegressionModel


class TestRegression(unittest.TestCase):
    """Test regression algorithms."""
    
    def setUp(self):
        X, y = make_regression(n_samples=500, n_features=5, noise=10, random_state=42)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
    
    def test_linear_regression(self):
        model = LinearRegressionModel()
        model.train(self.X_train, self.y_train)
        predictions = model.predict(self.X_test)
        self.assertEqual(len(predictions), len(self.y_test))
        
        metrics = model.evaluate(self.X_test, self.y_test)
        self.assertGreater(metrics['r2'], 0.5)
    
    def test_polynomial_regression(self):
        model = PolynomialRegressionModel(degree=2)
        model.train(self.X_train, self.y_train)
        predictions = model.predict(self.X_test)
        self.assertEqual(len(predictions), len(self.y_test))


if __name__ == '__main__':
    unittest.main()
