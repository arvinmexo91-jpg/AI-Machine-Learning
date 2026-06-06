# Data Directory

This directory is for storing sample datasets and data files.

## Recommended Datasets for Practice

### Classification
- Iris Dataset (sklearn built-in)
- Wine Dataset (sklearn built-in)
- Breast Cancer Dataset (sklearn built-in)
- MNIST (via tensorflow.keras.datasets)

### Regression
- Boston Housing (sklearn built-in)
- California Housing (sklearn built-in)
- Synthetic datasets (via sklearn.datasets.make_regression)

### Clustering
- Synthetic blobs (sklearn.datasets.make_blobs)
- Moon shapes (sklearn.datasets.make_moons)

### NLP
- 20 Newsgroups (sklearn.datasets.fetch_20newsgroups)
- IMDB Reviews (tensorflow.keras.datasets)

## Loading Data

```python
from src.utils.data_loader import DataLoader

# Load sklearn built-in dataset
X, y = DataLoader.load_sklearn_dataset('iris')

# Generate synthetic data
X, y = DataLoader.generate_classification(n_samples=1000, n_features=20)

# Split data
X_train, X_test, y_train, y_test = DataLoader.split_data(X, y)
```

## Note
Large data files should not be committed to Git. Use `.gitignore` to exclude:
- `*.csv` (large files)
- `*.h5` / `*.hdf5`
- `*.pkl` / `*.pickle`
- `*.npy` / `*.npz`
