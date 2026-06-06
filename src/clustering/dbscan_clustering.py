"""DBSCAN Density-Based Clustering."""

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score


class DBSCANClustering:
    """DBSCAN for density-based clustering - great for irregular shapes."""
    
    def __init__(self, eps=0.5, min_samples=5):
        self.model = DBSCAN(eps=eps, min_samples=min_samples)
    
    def fit_predict(self, X):
        return self.model.fit_predict(X)
    
    def evaluate(self, X, labels):
        # Exclude noise points (label = -1)
        mask = labels != -1
        if mask.sum() > 1 and len(set(labels[mask])) > 1:
            return {
                'n_clusters': len(set(labels)) - (1 if -1 in labels else 0),
                'n_noise': list(labels).count(-1),
                'silhouette': silhouette_score(X[mask], labels[mask])
            }
        return {'n_clusters': 0, 'n_noise': len(labels), 'silhouette': -1}


def demo():
    print("=" * 60)
    print("DBSCAN CLUSTERING - Moon Dataset")
    print("=" * 60)
    
    X, y = make_moons(n_samples=500, noise=0.1, random_state=42)
    
    dbscan = DBSCANClustering(eps=0.2, min_samples=5)
    labels = dbscan.fit_predict(X)
    metrics = dbscan.evaluate(X, labels)
    
    print(f"\nClusters found: {metrics['n_clusters']}")
    print(f"Noise points: {metrics['n_noise']}")
    print(f"Silhouette Score: {metrics['silhouette']:.4f}")


if __name__ == '__main__':
    demo()
