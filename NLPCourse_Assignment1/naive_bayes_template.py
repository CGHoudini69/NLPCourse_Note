"""
A simple Naive Bayes classifier template for text classification using NLTK movie reviews.
"""
import random
import math
import nltk
from nltk.corpus import movie_reviews
from collections import defaultdict, Counter

# Download required NLTK data
nltk.download('movie_reviews')
nltk.download('punkt')

class NaiveBayesClassifier:
    """A simple Naive Bayes text classifier with Laplace smoothing."""
    def __init__(self, k=0.5):
        self.k = k
        self.features = set()
        self.class_feature_counts = defaultdict(Counter)
        self.class_counts = Counter()
        self.total = 0

    def train(self, documents, labels):
        """Train the classifier with tokenized documents and their labels."""
        for tokens, label in zip(documents, labels):
            self.class_counts[label] += 1
            self.total += 1
            for token in set(tokens):
                self.features.add(token)
                self.class_feature_counts[label][token] += 1

    def predict(self, tokens):
        """Predict the label for a list of tokens."""
        # Initialize log probabilities with class priors
        log_probs = {cls: math.log(count / self.total)
                     for cls, count in self.class_counts.items()}
        # Update with token likelihoods
        for token in self.features:
            # Calculate smoothed probability of token in each class
            probs = {
                cls: (self.class_feature_counts[cls][token] + self.k)
                     / (self.class_counts[cls] + self.k * len(self.features))
                for cls in self.class_counts
            }
            for cls in log_probs:
                if token in tokens:
                    log_probs[cls] += math.log(probs[cls])
                else:
                    log_probs[cls] += math.log(1 - probs[cls])
        # Return the class with highest log probability
        return max(log_probs, key=log_probs.get)


def load_data(test_ratio=0.2, seed=0):
    """Load and split movie review data into training and testing sets."""
    documents, labels = [], []
    random.seed(seed)
    for category in movie_reviews.categories():
        for fileid in movie_reviews.fileids(category):
            tokens = [w.lower() for w in movie_reviews.words(fileid)]
            documents.append(tokens)
            labels.append(category)
    # Shuffle and split by test ratio
    combined = list(zip(documents, labels))
    random.shuffle(combined)
    split = int(len(combined) * (1 - test_ratio))
    train_set = combined[:split]
    test_set = combined[split:]
    return ([d for d, _ in train_set], [l for _, l in train_set],
            [d for d, _ in test_set], [l for _, l in test_set])


def main():
    # Load data
    train_X, train_Y, test_X, test_Y = load_data()
    # Train the model
    model = NaiveBayesClassifier(k=0.5)
    model.train(train_X, train_Y)
    # Evaluate accuracy
    correct = sum(1 for x, y in zip(test_X, test_Y)
                  if model.predict(x) == y)
    accuracy = correct / len(test_Y)
    print(f"Accuracy: {accuracy:.4f}")


if __name__ == '__main__':
    main()
