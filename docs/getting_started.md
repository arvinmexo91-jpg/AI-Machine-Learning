# Getting Started with AI & Machine Learning

## Prerequisites
- Python 3.8 or higher
- pip package manager
- Git (for cloning)

## Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/arvinmexo91-jpg/AI-Machine-Learning.git
cd AI-Machine-Learning
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

## Quick Examples

### Classification
```python
from src.classification.decision_tree import DecisionTreeClassifier

clf = DecisionTreeClassifier(max_depth=5)
clf.train(X_train, y_train)
predictions = clf.predict(X_test)
```

### Regression
```python
from src.regression.linear_regression import LinearRegressionModel

model = LinearRegressionModel()
model.train(X_train, y_train)
predictions = model.predict(X_test)
```

### Clustering
```python
from src.clustering.kmeans import KMeansClustering

kmeans = KMeansClustering(n_clusters=4)
kmeans.fit(X)
labels = kmeans.predict(X)
```

## Next Steps
- Explore the notebooks in `/notebooks` for interactive examples
- Read algorithm documentation in each module
- Run unit tests with `python -m pytest tests/`
