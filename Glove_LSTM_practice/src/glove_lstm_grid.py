"""
Glove + LSTM grid search implementation supporting n-grams for sentiment classification on NLTK movie reviews.
"""
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from itertools import product
from collections import Counter
import nltk

# Ensure reproducibility
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLOVE_PATH = os.path.join(BASE_DIR, 'data', 'glove.6B.100d.txt')

# Hyperparameter grid
EMBED_LIST  = [100, 128, 200]
HIDDEN_LIST = [128, 256]
NUM_LAYERS_LIST = [1, 2]
FC_LIST      = [64, 128]
LR_LIST      = [1e-3, 2e-3]
EPOCH_LIST   = [10, 15]
NGRAM_LIST   = [1, 2, 3]
BATCH_SIZE   = 32
MIN_FREQ     = 5

# Download dataset
nltk.download('movie_reviews')

# Prepare tokens with n-grams
def tokens_with_ngrams(tokens, n):
    """Return list of tokens augmented with n-grams up to n."""
    out = list(tokens)
    if n >= 2:
        out += [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
    if n >= 3:
        out += [f"{tokens[i]}_{tokens[i+1]}_{tokens[i+2]}" for i in range(len(tokens)-2)]
    return out

# Build vocabulary from training data
def build_vocab(docs, n):
    """Build vocabulary including tokens with frequency >= MIN_FREQ."""
    wc = Counter()
    for doc in docs:
        wc.update(tokens_with_ngrams(doc, n))
    return [w for w, c in wc.items() if c >= MIN_FREQ]

# Load GloVe embeddings for vocabulary
def load_glove_embeddings(path, vocab, embedding_dim):
    """Load GloVe vectors and return embedding matrix and word_to_ix map."""
    embeddings = np.random.uniform(-0.25, 0.25, (len(vocab) + 1, embedding_dim)).astype(np.float32)
    word_to_ix = {w: i+1 for i, w in enumerate(vocab)}  # 0 reserved for PAD
    found = 0
    with open(path, 'r', encoding='utf8') as f:
        for line in f:
            parts = line.strip().split()
            word = parts[0]
            if word in word_to_ix:
                vec = np.array(parts[1:], dtype=np.float32)
                embeddings[word_to_ix[word]] = vec
                found += 1
    print(f"Found {found}/{len(vocab)} words in GloVe.")
    return torch.tensor(embeddings), word_to_ix

# Collate function for DataLoader
def collate_batch(batch):
    """Pad sequences and return tensors for text, lengths, and labels."""
    texts, labels = zip(*batch)
    lengths = torch.tensor([len(x) for x in texts], dtype=torch.long)
    padded = pad_sequence(texts, batch_first=True, padding_value=0)
    labels = torch.tensor(labels, dtype=torch.long)
    return padded, lengths, labels

# LSTM classifier
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, fc_dim, num_classes, embedding_weights=None):
        super().__init__()
        # Embedding layer (pretrained or random)
        if embedding_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(embedding_weights, freeze=False, padding_idx=0)
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # LSTM encoder
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True)
        # Classification head
        self.fc1 = nn.Linear(hidden_dim, fc_dim)
        self.fc2 = nn.Linear(fc_dim, num_classes)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()

    def forward(self, x, lengths):
        emb = self.embedding(x)
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        out = h_n[-1]  # last hidden state
        out = self.dropout(self.relu(self.fc1(out)))
        return self.fc2(out)

# Train and evaluate for one hyperparameter set
def train_eval(train_X, train_Y, test_X, test_Y, ngram, emb_dim, hidden_dim, num_layers, fc_dim, lr, epochs):
    # Build vocab and load embeddings
    vocab = build_vocab(train_X, ngram)
    emb_weights, word_to_ix = load_glove_embeddings(GLOVE_PATH, vocab, emb_dim)
    # Encode documents
    def encode(doc):
        toks = tokens_with_ngrams(doc, ngram)
        idxs = [word_to_ix[w] for w in toks if w in word_to_ix]
        return torch.tensor(idxs if idxs else [0], dtype=torch.long)

    train_data = [(encode(x), y) for x, y in zip(train_X, train_Y)]
    loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)

    # Initialize model, loss, optimizer
    model = LSTMClassifier(vocab_size=len(vocab)+1,
                           embed_dim=emb_dim,
                           hidden_dim=hidden_dim,
                           num_layers=num_layers,
                           fc_dim=fc_dim,
                           num_classes=2,
                           embedding_weights=emb_weights).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training loop
    model.train()
    for epoch in range(1, epochs + 1):
        for padded, lengths, labels in loader:
            padded, lengths, labels = padded.to(device), lengths.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(padded, lengths)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

    # Evaluation
    model.eval()
    correct = 0
    with torch.no_grad():
        for doc, label in zip(test_X, test_Y):
            idxs = encode(doc).to(device)
            padded = idxs.unsqueeze(0)
            lengths = torch.tensor([len(idxs)], device=device)
            pred = model(padded, lengths).argmax(dim=1).item()
            correct += int(pred == label)
    return correct / len(test_Y), model, word_to_ix

if __name__ == '__main__':
    # Load dataset
    train_X, train_Y, test_X, test_Y = [], [], [], []
    for polarity in nltk.corpus.movie_reviews.categories():
        label = 0 if polarity == 'neg' else 1
        for fid in nltk.corpus.movie_reviews.fileids(polarity):
            words = list(nltk.corpus.movie_reviews.words(fid))
            if random.random() < 0.2:
                test_X.append(words)
                test_Y.append(label)
            else:
                train_X.append(words)
                train_Y.append(label)

    # Grid search over hyperparameters
    best_acc = 0.0
    best_params = None
    best_model = None
    for params in product(NGRAM_LIST, EMBED_LIST, HIDDEN_LIST, NUM_LAYERS_LIST, FC_LIST, LR_LIST, EPOCH_LIST):
        acc, model, _ = train_eval(train_X, train_Y, test_X, test_Y, *params)
        print(f"Params {params} -> Acc: {acc:.4f}")
        if acc > best_acc:
            best_acc, best_params, best_model = acc, params, model
    print(f"Best accuracy: {best_acc:.4f} with params {best_params}")
