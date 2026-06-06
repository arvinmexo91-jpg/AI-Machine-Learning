"""Text Classification using TF-IDF and ML models."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


class TextClassifier:
    """Text classification with multiple algorithm support."""
    
    def __init__(self, algorithm='nb', max_features=10000):
        self.algorithm = algorithm
        
        if algorithm == 'nb':
            clf = MultinomialNB()
        elif algorithm == 'lr':
            clf = LogisticRegression(max_iter=1000)
        elif algorithm == 'svm':
            clf = LinearSVC(max_iter=1000)
        
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))),
            ('clf', clf)
        ])
    
    def train(self, X_train, y_train):
        self.pipeline.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        return self.pipeline.predict(X)
    
    def evaluate(self, X_test, y_test, class_names=None):
        y_pred = self.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'report': classification_report(y_test, y_pred, target_names=class_names)
        }


def demo():
    print("=" * 60)
    print("TEXT CLASSIFICATION - News Groups")
    print("=" * 60)
    
    from sklearn.datasets import fetch_20newsgroups
    
    categories = ['sci.space', 'comp.graphics', 'rec.sport.baseball', 'talk.politics.guns']
    
    train_data = fetch_20newsgroups(subset='train', categories=categories)
    test_data = fetch_20newsgroups(subset='test', categories=categories)
    
    for algo in ['nb', 'lr', 'svm']:
        clf = TextClassifier(algorithm=algo)
        clf.train(train_data.data, train_data.target)
        metrics = clf.evaluate(test_data.data, test_data.target, categories)
        print(f"\n{algo.upper()} Accuracy: {metrics['accuracy']:.4f}")


if __name__ == '__main__':
    demo()
