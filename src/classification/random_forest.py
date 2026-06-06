"""Random Forest Classifier - Ensemble of Decision Trees."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier as SklearnRF
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import load_iris, load_wine


class RandomForestClassifier:
    """Random Forest with hyperparameter tuning."""
    
    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        self.model = SklearnRF(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
    
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test, class_names=None):
        y_pred = self.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'report': classification_report(y_test, y_pred, target_names=class_names)
        }
    
    def hyperparameter_tune(self, X, y, param_grid=None):
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10]
            }
        
        grid_search = GridSearchCV(
            SklearnRF(random_state=42),
            param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )
        grid_search.fit(X, y)
        
        self.model = grid_search.best_estimator_
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_
        }
    
    def get_feature_importance(self, feature_names=None):
        importance = self.model.feature_importances_
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(len(importance))]
        return pd.DataFrame({'Feature': feature_names, 'Importance': importance}).sort_values('Importance', ascending=False)


def demo():
    print("=" * 60)
    print("RANDOM FOREST CLASSIFIER - Wine Dataset")
    print("=" * 60)
    
    wine = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        wine.data, wine.target, test_size=0.3, random_state=42
    )
    
    clf = RandomForestClassifier(n_estimators=100)
    clf.train(X_train, y_train)
    metrics = clf.evaluate(X_test, y_test, wine.target_names)
    
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"\n{metrics['report']}")
    
    importance = clf.get_feature_importance(wine.feature_names)
    print(f"\nTop 5 Features:\n{importance.head().to_string(index=False)}")


if __name__ == '__main__':
    demo()
