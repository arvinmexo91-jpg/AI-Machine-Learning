"""Model Evaluation Metrics and Utilities."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score, calinski_harabasz_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import cross_val_score, learning_curve


class ModelEvaluator:
    """Comprehensive model evaluation toolkit."""
    
    @staticmethod
    def classification_metrics(y_true, y_pred, average='weighted'):
        """Calculate all classification metrics."""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            'f1': f1_score(y_true, y_pred, average=average, zero_division=0)
        }
    
    @staticmethod
    def regression_metrics(y_true, y_pred):
        """Calculate all regression metrics."""
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        }
    
    @staticmethod
    def clustering_metrics(X, labels):
        """Calculate clustering quality metrics."""
        return {
            'silhouette': silhouette_score(X, labels),
            'calinski_harabasz': calinski_harabasz_score(X, labels),
            'n_clusters': len(set(labels))
        }
    
    @staticmethod
    def cross_validate_model(model, X, y, cv=5, scoring='accuracy'):
        """Perform cross-validation."""
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        return {
            'mean': scores.mean(),
            'std': scores.std(),
            'scores': scores
        }
    
    @staticmethod
    def get_learning_curve(model, X, y, cv=5, train_sizes=None):
        """Generate learning curve data."""
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)
        
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X, y, cv=cv, train_sizes=train_sizes, scoring='accuracy'
        )
        
        return {
            'train_sizes': train_sizes_abs,
            'train_mean': train_scores.mean(axis=1),
            'train_std': train_scores.std(axis=1),
            'val_mean': val_scores.mean(axis=1),
            'val_std': val_scores.std(axis=1)
        }
    
    @staticmethod
    def compare_models(models_dict, X_test, y_test, task='classification'):
        """Compare multiple models side by side."""
        results = {}
        
        for name, model in models_dict.items():
            y_pred = model.predict(X_test)
            
            if task == 'classification':
                results[name] = ModelEvaluator.classification_metrics(y_test, y_pred)
            elif task == 'regression':
                results[name] = ModelEvaluator.regression_metrics(y_test, y_pred)
        
        return results


def demo():
    print("=" * 60)
    print("MODEL EVALUATOR DEMO")
    print("=" * 60)
    
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    
    X, y = make_classification(n_samples=500, n_features=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    metrics = ModelEvaluator.classification_metrics(y_test, y_pred)
    print(f"\nClassification Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    cv_results = ModelEvaluator.cross_validate_model(model, X, y)
    print(f"\nCross-Validation:")
    print(f"  Mean Accuracy: {cv_results['mean']:.4f} (+/- {cv_results['std']:.4f})")


if __name__ == '__main__':
    demo()
