"""Data Visualization Utilities."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.decomposition import PCA


class DataVisualizer:
    """Visualization tools for ML analysis."""
    
    def __init__(self, style='seaborn-v0_8-whitegrid'):
        try:
            plt.style.use(style)
        except:
            pass
        sns.set_palette('husl')
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names=None, title='Confusion Matrix'):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
        disp.plot(ax=ax, cmap='Blues', values_format='d')
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_feature_importance(self, feature_names, importance_values, title='Feature Importance'):
        """Plot feature importance bar chart."""
        indices = np.argsort(importance_values)[::-1]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(range(len(importance_values)), importance_values[indices])
        ax.set_xticks(range(len(feature_names)))
        ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel('Importance')
        plt.tight_layout()
        return fig
    
    def plot_decision_boundary(self, X, y, model, title='Decision Boundary'):
        """Plot 2D decision boundary."""
        if X.shape[1] > 2:
            pca = PCA(n_components=2)
            X = pca.fit_transform(X)
        
        h = 0.02
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
        
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
        scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.colorbar(scatter)
        plt.tight_layout()
        return fig
    
    def plot_training_history(self, history, title='Training History'):
        """Plot training/validation loss and accuracy."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        axes[0].plot(history['loss'], label='Training Loss', linewidth=2)
        if 'val_loss' in history:
            axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_title('Loss', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy
        if 'accuracy' in history:
            axes[1].plot(history['accuracy'], label='Training Accuracy', linewidth=2)
        if 'val_accuracy' in history:
            axes[1].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[1].set_title('Accuracy', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_correlation_matrix(self, data, title='Feature Correlations'):
        """Plot correlation heatmap."""
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(data.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax, center=0)
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_clusters_2d(self, X, labels, centers=None, title='Cluster Visualization'):
        """Plot 2D cluster visualization."""
        if X.shape[1] > 2:
            pca = PCA(n_components=2)
            X = pca.fit_transform(X)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.6, edgecolors='black', linewidth=0.5)
        
        if centers is not None:
            if centers.shape[1] > 2:
                centers = pca.transform(centers)
            ax.scatter(centers[:, 0], centers[:, 1], c='red', marker='X', s=200, edgecolors='black', linewidth=2, label='Centers')
            ax.legend()
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.colorbar(scatter, label='Cluster')
        plt.tight_layout()
        return fig


def demo():
    print("=" * 60)
    print("VISUALIZATION DEMO")
    print("=" * 60)
    print("\nVisualization classes available:")
    print("  - plot_confusion_matrix()")
    print("  - plot_feature_importance()")
    print("  - plot_decision_boundary()")
    print("  - plot_training_history()")
    print("  - plot_correlation_matrix()")
    print("  - plot_clusters_2d()")
    print("\nNote: Run individual models to generate visualizations.")


if __name__ == '__main__':
    demo()
