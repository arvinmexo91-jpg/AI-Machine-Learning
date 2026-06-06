"""RNN Text Generator using LSTM."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


class RNNTextGenerator:
    """LSTM-based text generation model."""
    
    def __init__(self, vocab_size=5000, embedding_dim=128, rnn_units=256, seq_length=50):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.rnn_units = rnn_units
        self.seq_length = seq_length
        self.tokenizer = Tokenizer(num_words=vocab_size, oov_token='<OOV>')
    
    def _build_model(self):
        model = models.Sequential([
            layers.Embedding(self.vocab_size, self.embedding_dim, input_length=self.seq_length),
            layers.LSTM(self.rnn_units, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(self.rnn_units),
            layers.Dropout(0.2),
            layers.Dense(self.vocab_size, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        self.model = model
        return model
    
    def prepare_data(self, text):
        """Prepare training sequences from text."""
        self.tokenizer.fit_on_texts([text])
        sequences = []
        words = text.split()
        
        for i in range(self.seq_length, len(words)):
            seq = words[i-self.seq_length:i+1]
            sequences.append(' '.join(seq))
        
        token_sequences = self.tokenizer.texts_to_sequences(sequences)
        token_sequences = np.array(token_sequences)
        
        X = token_sequences[:, :-1]
        y = token_sequences[:, -1]
        
        return X, y
    
    def train(self, text, epochs=20, batch_size=128):
        X, y = self.prepare_data(text)
        self._build_model()
        self.history = self.model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0)
        return self
    
    def generate(self, seed_text, num_words=50, temperature=1.0):
        """Generate text from seed."""
        result = seed_text.split()
        
        for _ in range(num_words):\            token_list = self.tokenizer.texts_to_sequences([' '.join(result[-self.seq_length:])])[0]\            token_list = pad_sequences([token_list], maxlen=self.seq_length, padding='pre')
            predictions = self.model.predict(token_list, verbose=0)[0]
            
            # Apply temperature
            predictions = np.log(predictions + 1e-8) / temperature
            predictions = np.exp(predictions) / np.sum(np.exp(predictions))
            
            predicted_idx = np.random.choice(len(predictions), p=predictions)
            
            for word, idx in self.tokenizer.word_index.items():
                if idx == predicted_idx:
                    result.append(word)
                    break
        
        return ' '.join(result)


def demo():
    print("=" * 60)
    print("RNN TEXT GENERATOR - LSTM")
    print("=" * 60)
    
    sample_text = """Machine learning is a branch of artificial intelligence that focuses on building applications that learn from data and improve their accuracy over time without being programmed to do so. In data science, machine learning is a method used to devise complex models and algorithms that lend themselves to prediction. This is referred to as supervised learning. Machine learning is closely related to computational statistics, which focuses on making predictions using computers. The study of mathematical optimization delivers methods, theory and application domains to the field of machine learning. Data mining is a related field of study, focusing on exploratory data analysis through unsupervised learning."""
    
    generator = RNNTextGenerator(vocab_size=1000, seq_length=10)
    generator.train(sample_text, epochs=50, batch_size=32)
    
    generated = generator.generate("machine learning is", num_words=30, temperature=0.8)
    print(f"\nGenerated text:\n{generated}")
    
    return generator


if __name__ == '__main__':
    demo()
