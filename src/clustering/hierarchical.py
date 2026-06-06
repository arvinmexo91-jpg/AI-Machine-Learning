"""Hierarchical (Agglomerative) Clustering."""

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score


class HierarchicalClustering:
    """Agglomerative Hierarchical Clustering."""
    
    def __init__(self, n_clusters=3, linkage='ward'):
        self.n_clusters = n_clusters
        self.linkage = linkage
    
    def fit_predict(self, X):
        model = AgglomerativeClustering(n_clusters=self.n_clusters, linkage=self.linkage)
        return model.fit_predict(X)
    
    def evaluate(self, X, labels):
        return {
            'n_clusters': len(set(labels)),
            'silhouette': silhouette_score(X, labels)
        }


def demo():
    print("=" * 60)
    print("HIERARCHICAL CLUSTERING")
    print("=" * 60)
    
    X, y = make_blobs(n_samples=300, centers=3, random_state=42)
    
    for linkage in ['ward', 'complete', 'average']:
        hc = HierarchicalClustering(n_clusters=3, linkage=linkage)
        labels = hc.fit_predict(X)
        metrics = hc.evaluate(X, labels)
        print(f"\n{linkage.upper()} Linkage:")
        print(f"  Silhouette Score: {metrics['silhouette']:.4f}")


if __name__ == '__main__':
    demo()
