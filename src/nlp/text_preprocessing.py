"""Text Preprocessing Utilities for NLP."""

import re
import string
from collections import Counter


class TextPreprocessor:
    """Complete text preprocessing pipeline."""
    
    def __init__(self, lowercase=True, remove_punctuation=True, remove_numbers=False):
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.stop_words = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'shall', 'can', 'need', 'dare', 'ought',
            'used', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
            'as', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
            'between', 'out', 'off', 'over', 'under', 'again', 'further', 'then',
            'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'both',
            'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
            'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't',
            'just', 'don', 'now', 'and', 'but', 'or', 'if', 'this', 'that', 'these',
            'those', 'i', 'me', 'my', 'we', 'our', 'you', 'your', 'he', 'him', 'his',
            'she', 'her', 'it', 'its', 'they', 'them', 'their'
        }
    
    def clean_text(self, text):
        """Basic text cleaning."""
        if self.lowercase:
            text = text.lower()
        text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
        text = re.sub(r'http\S+|www.\S+', '', text)  # Remove URLs
        text = re.sub(r'\S+@\S+', '', text)  # Remove emails
        if self.remove_numbers:
            text = re.sub(r'\d+', '', text)
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text):
        """Split text into tokens."""
        return text.split()
    
    def remove_stopwords(self, tokens):
        """Remove common stop words."""
        return [t for t in tokens if t not in self.stop_words]
    
    def simple_stem(self, word):
        """Basic suffix stripping stemmer."""
        for suffix in ['ing', 'ly', 'ment', 'ness', 'tion', 'sion', 'able', 'ful', 'less', 'ous', 'ive', 'ed', 'er', 'es', 's']:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                return word[:-len(suffix)]
        return word
    
    def preprocess(self, text, remove_stopwords=True, stemming=False):
        """Full preprocessing pipeline."""
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        if remove_stopwords:
            tokens = self.remove_stopwords(tokens)
        if stemming:
            tokens = [self.simple_stem(t) for t in tokens]
        return tokens
    
    def get_word_frequency(self, texts, top_n=20):
        """Get most common words from a corpus."""
        all_tokens = []
        for text in texts:
            all_tokens.extend(self.preprocess(text))
        return Counter(all_tokens).most_common(top_n)


def demo():
    print("=" * 60)
    print("TEXT PREPROCESSING DEMO")
    print("=" * 60)
    
    preprocessor = TextPreprocessor()
    
    sample_texts = [
        "The quick brown fox jumps over the lazy dog!",
        "Machine Learning is transforming how we build AI applications.",
        "Natural Language Processing (NLP) enables computers to understand text.",
        "Deep learning models have achieved state-of-the-art results in NLP tasks."
    ]
    
    for text in sample_texts:
        print(f"\nOriginal: {text}")
        tokens = preprocessor.preprocess(text, stemming=True)
        print(f"Processed: {' '.join(tokens)}")
    
    print(f"\nWord Frequency:")
    for word, count in preprocessor.get_word_frequency(sample_texts):
        print(f"  {word}: {count}")


if __name__ == '__main__':
    demo()
