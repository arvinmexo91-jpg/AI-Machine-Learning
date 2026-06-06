"""Unit tests for classification modules."""

import unittest
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from src.classification.decision_tree import DecisionTreeClassifier
from src.classification.random_forest import RandomForestClassifier
from src.classification.logistic_regression import LogisticRegressionClassifier


class TestClassification(unittest.TestCase):
    """Test classification algorithms."""
    
    def setUp(self):
        iris = load_iris()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            iris.data, iris.target, test_size=0.3, random_state=42
        )
    
    def test_decision_tree(self):
        clf = DecisionTreeClassifier()
        clf.train(self.X_train, self.y_train)
        predictions = clf.predict(self.X_test)
        self.assertEqual(len(predictions), len(self.y_test))
        
        metrics = clf.evaluate(self.X_test, self.y_test)
        self.assertGreater(metrics['accuracy'], 0.8)
    
    def test_random_forest(self):
        clf = RandomForestClassifier()
        clf.train(self.X_train, self.y_train)
        predictions = clf.predict(self.X_test)
        self.assertEqual(len(predictions), len(self.y_test))
        
        metrics = clf.evaluate(self.X_test, self.y_test)
        self.assertGreater(metrics['accuracy'], 0.8)
    
    def test_logistic_regression(self):
        clf = LogisticRegressionClassifier()
        clf.train(self.X_train, self.y_train)
        predictions = clf.predict(self.X_test)
        self.assertEqual(len(predictions), len(self.y_test))


if __name__ == '__main__':
    unittest.main()
