"""K-Means Clustering Implementation."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score, calinski_harabasz_score


class KMeansClustering:
    """K-Means with elbow method and silhouette analysis."""
    
    def __init__(self, n_clusters=3, random_state=42):
        self.n_clusters = n_clusters
        self.model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    
    def fit(self, X):
        self.model.fit(X)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def evaluate(self, X):
        labels = self.model.labels_
        return {
            'inertia': self.model.inertia_,
            'silhouette': silhouette_score(X, labels),
            'calinski_harabasz': calinski_harabasz_score(X, labels),
            'cluster_centers': self.model.cluster_centers_
        }
    
    def elbow_method(self, X, max_k=10):
        """Find optimal K using elbow method."""
        inertias = []
        silhouettes = []
        
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X)
            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(X, km.labels_))
        
        return {
            'k_values': list(range(2, max_k + 1)),
            'inertias': inertias,
            'silhouettes': silhouettes,
            'best_k': list(range(2, max_k + 1))[np.argmax(silhouettes)]
        }


def demo():
    print("=" * 60)
    print("K-MEANS CLUSTERING - Synthetic Dataset")
    print("=" * 60)
    
    X, y_true = make_blobs(n_samples=500, centers=4, cluster_std=0.60, random_state=42)
    
    # Fit K-Means
    kmeans = KMeansClustering(n_clusters=4)
    kmeans.fit(X)
    metrics = kmeans.evaluate(X)
    
    print(f"\nClustering Metrics:")
    print(f"  Inertia: {metrics['inertia']:.2f}")
    print(f"  Silhouette Score: {metrics['silhouette']:.4f}")
    print(f"  Calinski-Harabasz: {metrics['calinski_harabasz']:.2f}")
    
    # Elbow method
    elbow = kmeans.elbow_method(X, max_k=8)
    print(f"\nOptimal K (Silhouette): {elbow['best_k']}")
    
    return kmeans


if __name__ == '__main__':
    demo()
