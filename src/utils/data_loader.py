"""Data Loading and Preprocessing Utilities."""

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_iris, load_wine, load_breast_cancer, load_digits,
    make_classification, make_regression, make_blobs, make_moons
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder


class DataLoader:
    """Utility class for loading and preprocessing datasets."""
    
    @staticmethod
    def load_sklearn_dataset(name='iris'):
        """Load a built-in sklearn dataset."""
        datasets = {
            'iris': load_iris,
            'wine': load_wine,
            'breast_cancer': load_breast_cancer,
            'digits': load_digits
        }
        
        if name not in datasets:
            raise ValueError(f"Dataset '{name}' not found. Available: {list(datasets.keys())}")
        
        data = datasets[name]()
        return pd.DataFrame(data.data, columns=data.feature_names), pd.Series(data.target, name='target')
    
    @staticmethod
    def generate_classification(n_samples=1000, n_features=20, n_classes=2):
        """Generate synthetic classification data."""
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            n_informative=n_features // 2,
            random_state=42
        )
        return pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)]), pd.Series(y, name='target')
    
    @staticmethod
    def generate_regression(n_samples=1000, n_features=10, noise=10):
        """Generate synthetic regression data."""
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            noise=noise,
            random_state=42
        )
        return pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)]), pd.Series(y, name='target')
    
    @staticmethod
    def generate_clustering(n_samples=500, n_clusters=4):
        """Generate synthetic clustering data."""
        X, y = make_blobs(n_samples=n_samples, centers=n_clusters, random_state=42)
        return pd.DataFrame(X, columns=['x', 'y']), pd.Series(y, name='cluster')
    
    @staticmethod
    def split_data(X, y, test_size=0.2, random_state=42):
        """Split data into train/test sets."""
        return train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    @staticmethod
    def scale_data(X_train, X_test, method='standard'):
        """Scale features using StandardScaler or MinMaxScaler."""
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, scaler
    
    @staticmethod
    def handle_missing_values(df, strategy='mean'):
        """Handle missing values in DataFrame."""
        if strategy == 'mean':
            return df.fillna(df.mean())
        elif strategy == 'median':
            return df.fillna(df.median())
        elif strategy == 'mode':
            return df.fillna(df.mode().iloc[0])
        elif strategy == 'drop':
            return df.dropna()
        return df


def demo():
    print("=" * 60)
    print("DATA LOADER DEMO")
    print("=" * 60)
    
    loader = DataLoader()
    
    # Load sklearn dataset
    X, y = loader.load_sklearn_dataset('iris')
    print(f"\nIris Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    
    # Generate synthetic data
    X_syn, y_syn = loader.generate_classification(n_samples=500, n_features=10)
    print(f"Synthetic Classification: {X_syn.shape[0]} samples, {X_syn.shape[1]} features")
    
    # Split and scale
    X_train, X_test, y_train, y_test = loader.split_data(X_syn, y_syn)
    X_train_scaled, X_test_scaled, scaler = loader.scale_data(X_train, X_test)
    
    print(f"\nTrain set: {X_train_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")
    print(f"Scaler: {type(scaler).__name__}")


if __name__ == '__main__':
    demo()
