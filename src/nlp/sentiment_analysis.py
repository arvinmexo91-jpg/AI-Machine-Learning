"""Sentiment Analysis using ML."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


class SentimentAnalyzer:
    """Sentiment analyzer for text data."""
    
    def __init__(self):
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('clf', LogisticRegression(max_iter=1000))
        ])
        self.sentiment_map = {0: 'Negative', 1: 'Positive'}
    
    def train(self, X_train, y_train):
        self.pipeline.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        predictions = self.pipeline.predict(X)
        return [self.sentiment_map.get(p, 'Unknown') for p in predictions]
    
    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        y_pred = self.pipeline.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'report': classification_report(y_test, y_pred, target_names=['Negative', 'Positive'])
        }


def demo():
    print("=" * 60)
    print("SENTIMENT ANALYSIS - Movie Reviews")
    print("=" * 60)
    
    # Sample data (in production, use IMDB or similar dataset)
    positive_reviews = [
        "This movie was absolutely fantastic! Great acting and storyline.",
        "A masterpiece of modern cinema. Highly recommended!",
        "Brilliant performances and stunning visuals throughout.",
        "One of the best films I have ever seen. Truly remarkable.",
        "An incredible journey from start to finish. Loved every minute!"
    ] * 20
    
    negative_reviews = [
        "Terrible movie. Waste of time and money.",
        "The worst film I have seen this year. Absolutely awful.",
        "Poor acting and a nonsensical plot. Very disappointing.",
        "Don't bother watching this. Complete disaster.",
        "Boring and predictable. I fell asleep halfway through.",
    ] * 20
    
    X = positive_reviews + negative_reviews
    y = [1] * len(positive_reviews) + [0] * len(negative_reviews)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    analyzer = SentimentAnalyzer()
    analyzer.train(X_train, y_train)
    metrics = analyzer.evaluate(X_test, y_test)
    
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"\n{metrics['report']}")
    
    # Test on new examples
    test_texts = [
        "I absolutely loved this film! Amazing quality.",
        "This was a complete waste of time. Terrible.",
        "Pretty good overall, but had some flaws."
    ]
    
    predictions = analyzer.predict(test_texts)
    probabilities = analyzer.predict_proba(test_texts)
    
    print("\nPredictions on new texts:")
    for text, pred, proba in zip(test_texts, predictions, probabilities):
        print(f"  '{text[:50]}...' -> {pred} (confidence: {max(proba):.2f})")


if __name__ == '__main__':
    demo()
