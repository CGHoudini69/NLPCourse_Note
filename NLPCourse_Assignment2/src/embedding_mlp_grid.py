"""
Grid search version of text classifier using PyTorch EmbeddingBag.
Pipeline:
- Tokenize and lowercase via NLTK
- Add bigram features
- Build vocabulary with minimum frequency
- Hyperparameter grid search over embedding size, hidden layers, dropouts, learning rate, weight decay, epochs
- Log results to file and select best model
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import nltk
from nltk.corpus import movie_reviews
from collections import Counter
import itertools
import datetime
import random

# Set random seeds for reproducibility
random.seed(0)
torch.manual_seed(0)
np.random.seed(0)

# Download NLTK data
nltk.download('movie_reviews')
nltk.download('punkt')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Global minimum frequency for vocabulary
MIN_FREQ = 5
# Hyperparameter search space
grid_params = {
    'EMBED_LIST': [128],
    'FC1_LIST': [128],
    'FC2_LIST': [64],
    'EMB_DROPOUTS': [0.2],
    'HID_DROPOUTS': [0.5],
    'LR_LIST': [2e-3],
    'WD_LIST': [1e-4],
    'EPOCH_LIST': [18],
    'BATCH_SIZE': 32
}

# ------- Model Definition -------
class TextClassifier(nn.Module):
    def __init__(self, vocab, emb_dim, fc1_dim, fc2_dim, drop_emb, drop_hid):
        super().__init__()
        # Mapping from token to index
        self.word_to_ix = {w: i for i, w in enumerate(vocab)}
        vocab_size = len(vocab)
        # EmbeddingBag aggregates embeddings by mean
        self.emb = nn.EmbeddingBag(vocab_size, emb_dim, mode='mean')
        self.emb_dropout = nn.Dropout(drop_emb)
        # Fully connected layers
        self.fc1 = nn.Linear(emb_dim, fc1_dim)
        self.fc2 = nn.Linear(fc1_dim, fc2_dim)
        self.out = nn.Linear(fc2_dim, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(drop_hid)
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, inputs, offsets):
        x = self.emb_dropout(self.emb(inputs, offsets))
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        return self.out(x)

# ------- Data Preparation -------
def add_bigrams(tokens):
    # Create bigram tokens from a list of tokens
    return tokens + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]

def build_vocab(docs):
    # Build vocabulary of tokens appearing at least MIN_FREQ times
    wc = Counter()
    for d in docs:
        wc.update(add_bigrams(d))
    return [w for w, c in wc.items() if c >= MIN_FREQ]

def make_doc_vector(doc, word_to_ix):
    # Convert document tokens to tensor of indices
    idxs = [word_to_ix[w] for w in add_bigrams(doc) if w in word_to_ix]
    return torch.tensor(idxs if idxs else [0], dtype=torch.long)

def generate_batch(batch):
    # Collate function for DataLoader
    labels = torch.tensor([b[0] for b in batch], dtype=torch.long)
    texts = [b[1] for b in batch]
    offsets = torch.tensor([0] + [len(t) for t in texts[:-1]]).cumsum(0)
    return torch.cat(texts), offsets, labels

# ------- Grid Search Training -------
def load_data(test_ratio=0.2):
    docs, labels = [], []
    for pol in movie_reviews.categories():
        lbl = 0 if pol == 'neg' else 1
        for fid in movie_reviews.fileids(pol):
            tokens = [w for w in movie_reviews.words(fid)]
            docs.append(tokens)
            labels.append(lbl)
    # Split into train/test by random sampling
    combined = list(zip(docs, labels))
    random.shuffle(combined)
    split = int(len(combined) * (1 - test_ratio))
    train_set = combined[:split]
    test_set = combined[split:]
    return train_set, test_set


def grid_search():
    train_set, test_set = load_data()
    train_docs, train_labels = zip(*train_set)
    # Build vocabulary and training records
    vocab = build_vocab(train_docs)
    train_records = [[torch.tensor([y]), make_doc_vector(x, {w:i for i,w in enumerate(vocab)})]
                     for x, y in train_set]
    loader_kwargs = dict(batch_size=grid_params['BATCH_SIZE'], shuffle=True,
                         collate_fn=generate_batch)
    # Prepare grid combinations
    grid = list(itertools.product(
        grid_params['EMBED_LIST'], grid_params['FC1_LIST'], grid_params['FC2_LIST'],
        grid_params['EMB_DROPOUTS'], grid_params['HID_DROPOUTS'],
        grid_params['LR_LIST'], grid_params['WD_LIST'], grid_params['EPOCH_LIST']
    ))
    best_acc = 0.0
    log_file = 'grid_search_results.txt'
    # Write header to log
    with open(log_file, 'w', encoding='utf8') as f:
        f.write(f"# Grid search started {datetime.datetime.now()}\n")
        f.write("run\temb\tfc1\tfc2\tdrop_emb\tdrop_hid\tlr\twd\tepochs\taccuracy\n")

    # Iterate over all hyperparameter combinations
    for idx, params in enumerate(grid, 1):
        emb_dim, fc1_dim, fc2_dim, d_emb, d_hid, lr, wd, epochs = params
        print(f"Run {idx}/{len(grid)}: emb={emb_dim}, fc1={fc1_dim}, fc2={fc2_dim}, ...")
        # Build DataLoader
        loader = DataLoader(train_records, **loader_kwargs)
        # Initialize model, optimizer, loss
        model = TextClassifier(vocab, emb_dim, fc1_dim, fc2_dim, d_emb, d_hid).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        loss_fn = nn.CrossEntropyLoss().to(device)
        # Training loop
        for epoch in range(epochs):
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
        corr, tot = 0, 0
        with torch.no_grad():
            for x, y in test_set:
                vec = make_doc_vector(x, model.word_to_ix).to(device)
                pred = model(vec, torch.tensor([0], device=device))
                corr += (pred.argmax() == y)
                tot += 1
        acc = corr / tot
        # Log and update best
        with open(log_file, 'a', encoding='utf8') as f:
            f.write(f"{idx}\t{emb_dim}\t{fc1_dim}\t{fc2_dim}\t{d_emb}\t{d_hid}\t{lr}\t{wd}\t{epochs}\t{acc:.4f}\n")
        if acc > best_acc:
            best_acc = acc
    print(f"Best accuracy: {best_acc:.4f}")
    return best_acc

if __name__ == '__main__':
    best = grid_search()
    print(f"Final best accuracy: {best:.4f}")
