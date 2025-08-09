# PyTorch Text Classifier Grid Search

This repository contains two implementations of a PyTorch-based text classifier on the NLTK movie reviews dataset:

- `src/embedding_mlp_grid.py`: Hyperparameter grid search version logging results and selecting the best model.
- `src/embedding_mlp_template.py`: Simplified template version with fixed hyperparameters.
- `grid_search_results.txt`: Tab-separated log of grid search runs and accuracies.

## Requirements

- torch
- numpy
- nltk

Install dependencies:

```powershell
pip install torch numpy nltk
```

## Usage

- Run grid search:

```powershell
python src/embedding_mlp_grid.py
```

- Run template:

```powershell
python src/embedding_mlp_template.py
```

## Program Flow

### embedding_mlp_grid.py
1. Load and split NLTK movie reviews into training and test sets.
2. Build vocabulary of tokens and bigrams occurring above the frequency threshold.
3. Prepare `DataLoader` and define the hyperparameter grid (embedding size, hidden layers, dropouts, learning rate, weight decay, epochs).
4. For each parameter combination:
   - Initialize model, optimizer, and loss function.
   - Train the model for the specified number of epochs.
   - Evaluate on the test set and record accuracy in `grid_search_results.txt`.
5. Select and report the best-performing model and hyperparameters.

### embedding_mlp_template.py
1. Load and split NLTK movie reviews data.
2. Build vocabulary and create indexed datasets with bigrams.
3. Prepare `DataLoader` with fixed batch size.
4. Define model architecture and fixed hyperparameters (embedding dimension, hidden layers, epochs).
5. Train the model for a fixed number of epochs.
6. Evaluate and print accuracy on the test set.

## Structure

```plaintext
NLPCourse_Assignment2/
├── .gitignore
├── grid_search_results.txt
├── README.md
├── requirements.txt
└── src
    ├── embedding_mlp_grid.py
    └── embedding_mlp_template.py
```

Grid search results are saved in `grid_search_results.txt`.
