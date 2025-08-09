"""
Template version of text classifier using PyTorch EmbeddingBag.
Process:
- Tokenize and lowercase via NLTK
- Build vocabulary with minimum frequency threshold
- Define a simple EmbeddingBag + MLP model
- Train for a fixed number of epochs
- Evaluate accuracy on the test set
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import nltk
from nltk.corpus import movie_reviews
from collections import Counter
import random

# Set random seeds for reproducibility
random.seed(0)
torch.manual_seed(0)
np.random.seed(0)

# Download NLTK data
nltk.download('movie_reviews')
nltk.download('punkt')

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Hyperparameters for template
EMBEDDING_DIM = 100
EPOCHS = 10
BATCH_SIZE = 16
MIN_FREQ = 10  # minimum token frequency to include in vocab

# ------- Model Definition -------
class TextClassifier(nn.Module):
    """EmbeddingBag-based text classifier with a two-layer MLP."""
    def __init__(self, vocab_size, embed_dim, hidden1, hidden2):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab_size, embed_dim, mode='mean')
        self.fc1 = nn.Linear(embed_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, 2)
        self.relu = nn.ReLU()

    def forward(self, inputs, offsets):
        x = self.emb(inputs, offsets)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.out(x)

# ------- Data Utilities -------

def add_bigrams(tokens):
    return tokens + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]


def build_vocab(docs):
    # Only include tokens with frequency >= MIN_FREQ
    counter = Counter()
    for doc in docs:
        counter.update(add_bigrams(doc))
    return [w for w, c in counter.items() if c >= MIN_FREQ]


def make_doc_vector(doc, word_to_ix):
    # Convert tokens to indices tensor
    idxs = [word_to_ix[w] for w in add_bigrams(doc) if w in word_to_ix]
    if not idxs:
        idxs = [0]
    return torch.tensor(idxs, dtype=torch.long)


def generate_batch(batch):
    labels = torch.tensor([b[0] for b in batch], dtype=torch.long)
    texts = [b[1] for b in batch]
    offsets = torch.tensor([0] + [len(t) for t in texts[:-1]]).cumsum(0)
    return torch.cat(texts), offsets, labels

# ------- Training and Evaluation -------
def load_data(test_ratio=0.2):
    docs, labels = [], []
    for pol in movie_reviews.categories():
        lbl = 0 if pol == 'neg' else 1
        for fid in movie_reviews.fileids(pol):
            tokens = [w.lower() for w in movie_reviews.words(fid)]
            docs.append(tokens)
            labels.append(lbl)
    # Shuffle and split
    combined = list(zip(docs, labels))
    random.shuffle(combined)
    split = int(len(combined) * (1 - test_ratio))
    return combined[:split], combined[split:]


def train_and_evaluate():
    # Load and split data
    train_set, test_set = load_data()
    train_docs, train_labels = zip(*train_set)
    # Build vocabulary and indexed dataset
    vocab = build_vocab(train_docs)
    word_to_ix = {w: i for i, w in enumerate(vocab)}
    train_records = [[torch.tensor([y]), make_doc_vector(x, word_to_ix)]
                     for x, y in train_set]
    loader = DataLoader(train_records, batch_size=BATCH_SIZE,
                        shuffle=True, collate_fn=generate_batch)
    # Initialize model, loss, optimizer
    model = TextClassifier(len(vocab), EMBEDDING_DIM, 50, 20).to(device)
    loss_fn = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters())
    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        for text, offsets, label in loader:
            text, offsets, label = text.to(device), offsets.to(device), label.to(device)
            optimizer.zero_grad()
            logits = model(text, offsets)
            loss = loss_fn(logits, label)
            loss.backward()
            optimizer.step()
    # Evaluation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_set:
            vec = make_doc_vector(x, word_to_ix).to(device)
            logits = model(vec, torch.tensor([0], device=device))
            pred = logits.argmax()
            correct += (pred == y)
            total += 1
    print(f"Accuracy: {correct/total:.4f}")

if __name__ == '__main__':
    train_and_evaluate()
