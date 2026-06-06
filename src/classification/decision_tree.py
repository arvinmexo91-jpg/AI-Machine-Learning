"""
Decision Tree Classifier Implementation
========================================

A Decision Tree is a supervised learning algorithm used for both classification
and regression tasks. It works by splitting the data into subsets based on
feature values, creating a tree-like structure of decisions.

Key Concepts:
- Information Gain: Measures the reduction in entropy after splitting
- Gini Impurity: Measures the probability of incorrect classification
- Pruning: Technique to reduce overfitting by removing branches

Use Cases:
- Customer churn prediction
- Medical diagnosis
- Credit risk assessment
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier as SklearnDT
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.datasets import load_iris, load_wine
import matplotlib.pyplot as plt


class DecisionTreeClassifier:
    """Wrapper class for Decision Tree Classification with visualization."""
    
    def __init__(self, max_depth=None, criterion='gini', random_state=42):
        """
        Initialize Decision Tree Classifier.
        
        Args:
            max_depth (int): Maximum depth of the tree
            criterion (str): Split criterion ('gini' or 'entropy')
            random_state (int): Random seed for reproducibility
        """
        self.max_depth = max_depth
        self.criterion = criterion
        self.random_state = random_state
        self.model = SklearnDT(
            max_depth=max_depth,
            criterion=criterion,
            random_state=random_state
        )
        self.history = {}
    
    def train(self, X_train, y_train):
        """Train the Decision Tree model."""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        """Make predictions on new data."""
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test, class_names=None):
        """Evaluate model performance with detailed metrics."""
        y_pred = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, 
                                                          target_names=class_names),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        self.history = metrics
        return metrics
    
    def cross_validate(self, X, y, cv=5):
        """Perform cross-validation."""
        scores = cross_val_score(self.model, X, y, cv=cv)
        return {
            'mean_accuracy': scores.mean(),
            'std_accuracy': scores.std(),
            'scores': scores
        }
    
    def plot_confusion_matrix(self, X_test, y_test, class_names=None):
        """Plot confusion matrix visualization."""
        y_pred = self.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
        disp.plot(ax=ax, cmap='Blues')
        plt.title('Decision Tree - Confusion Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def get_feature_importance(self, feature_names=None):
        """Get feature importance scores."""
        importance = self.model.feature_importances_
        
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(len(importance))]
        
        return pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)


def demo_iris_classification():
    """Demonstrate Decision Tree on Iris dataset."""
    print("=" * 60)
    print("DECISION TREE CLASSIFIER - Iris Dataset Demo")
    print("=" * 60)
    
    # Load dataset
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    class_names = iris.target_names
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Initialize and train
    clf = DecisionTreeClassifier(max_depth=5, criterion='entropy')
    clf.train(X_train, y_train)
    
    # Evaluate
    metrics = clf.evaluate(X_test, y_test, class_names)
    
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"\nClassification Report:\n{metrics['classification_report']}")
    
    # Cross-validation
    cv_results = clf.cross_validate(X, y)
    print(f"\nCross-Validation Accuracy: {cv_results['mean_accuracy']:.4f} (+/- {cv_results['std_accuracy']:.4f})")
    
    # Feature importance
    importance = clf.get_feature_importance(feature_names)
    print(f"\nFeature Importance:\n{importance.to_string(index=False)}")
    
    return clf


if __name__ == '__main__':
    demo_iris_classification()
