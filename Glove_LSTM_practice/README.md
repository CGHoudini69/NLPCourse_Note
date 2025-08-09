# GloVe + LSTM Sentiment Analysis

This repository implements a grid search over hyperparameters for an LSTM-based sentiment classifier using pre-trained GloVe embeddings on the NLTK movie reviews dataset.

## Structure

```
Glove_LSTM_practice/
├── .gitignore
├── data
│   └── glove.6B.100d.txt    # 100-dimensional GloVe embeddings
├── src
│   └── glove_lstm_grid.py   # GloVe + LSTM grid search implementation
└── README.md
```

## Requirements

- python >= 3.7
- torch
- numpy
- nltk

Install dependencies:

```powershell
pip install torch numpy nltk
```  

Download NLTK data:

```python
import nltk
nltk.download('movie_reviews')
```

## Usage

Run the grid search to train and evaluate models:
```powershell
python src\glove_lstm_grid.py
```

The script will:

1. Load and split NLTK movie reviews into training and test sets.
2. For each combination of hyperparameters (n-gram size, embedding dimension, LSTM hidden size, number of layers, fully-connected size, learning rate, epochs):
   - Build vocabulary of tokens and n-grams.
   - Load GloVe embeddings and initialize embedding matrix.
   - Encode documents and prepare a `DataLoader`.
   - Train an LSTM classifier for the specified number of epochs.
   - Evaluate accuracy on the test set.
3. Print results for each parameter set and report the best accuracy.

## Data

Place the GloVe file `glove.6B.100d.txt` in the `data/` folder. This file is available from the [GloVe website](https://nlp.stanford.edu/projects/glove/).
