"""
Naive Bayes classifier achieving >0.85 accuracy on NLTK movie reviews.
Pipeline:
- Lowercase tokens
- Remove stopwords
- Filter low-frequency words (threshold >= 2)
- Add bigram features
- Select top 3000 features
- Laplace smoothing with k=0.8
"""
import random
import math
import nltk
from nltk.corpus import movie_reviews, stopwords
from nltk.util import bigrams
from collections import defaultdict, Counter

# Download required NLTK data
nltk.download('movie_reviews')
nltk.download('stopwords')
nltk.download('punkt')


def load_documents(seed=0, test_ratio=0.2):
    """Load movie review data and split into training and test sets."""
    docs, labels = [], []
    random.seed(seed)
    for category in movie_reviews.categories():
        for fileid in movie_reviews.fileids(category):
            tokens = [w.lower() for w in movie_reviews.words(fileid)]
            docs.append(tokens)
            labels.append(category)
    combined = list(zip(docs, labels))
    random.shuffle(combined)
    split_index = int(len(combined) * (1 - test_ratio))
    train_data = combined[:split_index]
    test_data = combined[split_index:]
    return ([d for d, _ in train_data], [l for _, l in train_data],
            [d for d, _ in test_data], [l for _, l in test_data])


def preprocess(docs):
    """Remove English stopwords."""
    stop_words = set(stopwords.words('english'))
    return [[t for t in doc if t not in stop_words] for doc in docs]


def filter_low_freq(docs, threshold=2):
    """Filter out tokens appearing fewer times than threshold."""
    freq = Counter(token for doc in docs for token in doc)
    return [[t for t in doc if freq[t] >= threshold] for doc in docs]


def add_bigram_features(docs):
    """Augment token lists with bigram features prefixed by 'BI_'."""
    return [doc + ['BI_{}_{}'.format(a, b) for a, b in bigrams(doc)] for doc in docs]


def select_top_features(docs, top_n=3000):
    """Select top_n most frequent features from training data."""
    all_tokens = [t for doc in docs for t in set(doc)]
    most_common = [w for w, _ in Counter(all_tokens).most_common(top_n)]
    return set(most_common)


class NaiveBayesClassifier:
    """Naive Bayes text classifier with Laplace smoothing."""
    def __init__(self, k=0.8):
        self.k = k
        self.features = set()
        self.class_counts = Counter()
        self.feature_counts = defaultdict(Counter)
        self.total_docs = 0

    def train(self, docs, labels):
        """Train on token lists and corresponding labels."""
        for doc, label in zip(docs, labels):
            self.class_counts[label] += 1
            self.total_docs += 1
            for token in set(doc):
                self.features.add(token)
                self.feature_counts[label][token] += 1

    def predict(self, doc):
        """Predict class label for a single token list."""
        log_probs = {c: math.log(count / self.total_docs)
                     for c, count in self.class_counts.items()}
        for token in self.features:
            # Calculate smoothed probability for token
            probs = {c: (self.feature_counts[c][token] + self.k) /
                         (self.class_counts[c] + self.k * len(self.features))
                     for c in self.class_counts}
            for c in log_probs:
                if token in doc:
                    log_probs[c] += math.log(probs[c])
                else:
                    log_probs[c] += math.log(1 - probs[c])
        return max(log_probs, key=log_probs.get)


def evaluate(model, docs, labels):
    """Compute classification accuracy."""
    correct = sum(1 for doc, lbl in zip(docs, labels) if model.predict(doc) == lbl)
    return correct / len(labels)


def main():
    # Load and split data
    train_docs, train_labels, test_docs, test_labels = load_documents()
    # Preprocess and feature engineering
    train_sw = preprocess(train_docs)
    test_sw = preprocess(test_docs)
    train_filt = filter_low_freq(train_sw)
    test_filt = filter_low_freq(test_sw)
    train_bi = add_bigram_features(train_filt)
    test_bi = add_bigram_features(test_filt)
    features = select_top_features(train_bi)
    train_final = [[t for t in doc if t in features] for doc in train_bi]
    test_final = [[t for t in doc if t in features] for doc in test_bi]

    # Train and evaluate classifier
    model = NaiveBayesClassifier(k=0.8)
    model.train(train_final, train_labels)
    accuracy = evaluate(model, test_final, test_labels)
    print(f"Accuracy: {accuracy:.4f}")


if __name__ == '__main__':
    main()
