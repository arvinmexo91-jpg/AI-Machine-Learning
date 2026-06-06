"""Ridge and Lasso Regularized Regression."""

import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import make_regression
from sklearn.preprocessing import StandardScaler


class RidgeLassoModel:
    """Regularized regression models to prevent overfitting."""
    
    def __init__(self, model_type='ridge', alpha=1.0):
        self.model_type = model_type
        self.scaler = StandardScaler()
        
        if model_type == 'ridge':
            self.model = Ridge(alpha=alpha)
        elif model_type == 'lasso':
            self.model = Lasso(alpha=alpha)
        elif model_type == 'elasticnet':
            self.model = ElasticNet(alpha=alpha)
    
    def train(self, X_train, y_train):
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        return self
    
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred)
        }


def demo():
    print("=" * 60)
    print("RIDGE & LASSO REGRESSION - High Dimensional Data")
    print("=" * 60)
    
    X, y = make_regression(n_samples=500, n_features=20, n_informative=5, noise=15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    for model_type in ['ridge', 'lasso', 'elasticnet']:
        model = RidgeLassoModel(model_type=model_type, alpha=1.0)
        model.train(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)
        print(f"\n{model_type.upper()}:")
        print(f"  R² Score: {metrics['r2']:.4f}")
        print(f"  RMSE: {metrics['rmse']:.4f}")


if __name__ == '__main__':
    demo()
