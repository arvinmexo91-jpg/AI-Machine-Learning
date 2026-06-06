# Algorithm Guide

## Classification Algorithms

### Decision Tree
- **How it works**: Splits data based on feature values using information gain or Gini impurity
- **Pros**: Easy to interpret, handles both numerical and categorical data
- **Cons**: Prone to overfitting, unstable with small changes in data
- **Best for**: When interpretability is important

### Random Forest
- **How it works**: Ensemble of multiple decision trees with bagging
- **Pros**: Reduces overfitting, handles high dimensionality
- **Cons**: Less interpretable than single tree, slower
- **Best for**: When accuracy is more important than interpretability

### SVM (Support Vector Machine)
- **How it works**: Finds optimal hyperplane that maximizes margin between classes
- **Pros**: Effective in high dimensions, memory efficient
- **Cons**: Slow on large datasets, sensitive to feature scaling
- **Best for**: Text classification, high-dimensional data

### Logistic Regression
- **How it works**: Uses sigmoid function to model probability of binary outcomes
- **Pros**: Simple, interpretable, fast
- **Cons**: Assumes linear relationship, limited to linear boundaries
- **Best for**: Binary classification, baseline models

## Regression Algorithms

### Linear Regression
- **How it works**: Models relationship between features and target using linear equation
- **Pros**: Simple, interpretable, fast
- **Cons**: Assumes linearity, sensitive to outliers
- **Best for**: Continuous predictions with linear relationships

### Polynomial Regression
- **How it works**: Extends linear regression with polynomial features
- **Pros**: Captures non-linear relationships
- **Cons**: Prone to overfitting with high degrees
- **Best for**: Non-linear data with known polynomial structure

### Ridge/Lasso Regression
- **How it works**: Adds regularization term to prevent overfitting
- **Pros**: Prevents overfitting, Lasso performs feature selection
- **Cons**: Requires tuning regularization parameter
- **Best for**: High-dimensional data, multicollinearity

## Clustering Algorithms

### K-Means
- **How it works**: Partitions data into K clusters by minimizing within-cluster variance
- **Pros**: Simple, scalable, fast
- **Cons**: Requires specifying K, assumes spherical clusters
- **Best for**: Customer segmentation, image compression

### DBSCAN
- **How it works**: Groups points that are closely together, marks outliers as noise
- **Pros**: No need to specify K, handles irregular shapes, detects outliers
- **Cons**: Sensitive to parameters, struggles with varying densities
- **Best for**: Anomaly detection, spatial data

### Hierarchical Clustering
- **How it works**: Builds hierarchy of clusters using agglomerative or divisive approach
- **Pros**: No need to specify K, produces dendrogram
- **Cons**: Slow on large datasets, hard to handle big data
- **Best for**: Taxonomy creation, small datasets

## Neural Networks

### Feedforward Neural Network
- **How it works**: Layers of neurons with forward propagation and backpropagation
- **Pros**: Universal approximator, handles complex patterns
- **Cons**: Requires lots of data, computationally expensive
- **Best for**: Tabular data, general classification/regression

### CNN (Convolutional Neural Network)
- **How it works**: Uses convolutional layers to extract spatial features from images
- **Pros**: Excellent for image tasks, parameter sharing
- **Cons**: Requires lots of data, computationally expensive
- **Best for**: Image classification, object detection

### RNN (Recurrent Neural Network)
- **How it works**: Processes sequential data with memory of previous inputs
- **Pros**: Handles sequential data, variable length inputs
- **Cons**: Vanishing gradient problem, slow training
- **Best for**: Text generation, time series, speech
