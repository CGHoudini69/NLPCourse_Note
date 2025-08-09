"""
Final BERT-based text classification using a pre-trained and fine-tuned model.
"""
import numpy as np
import torch
import nltk
import random
import pandas as pd
from simpletransformers.classification import ClassificationModel

# Ensure reproducibility
random.seed(0)
torch.manual_seed(0)
np.random.seed(0)

# Download dataset
nltk.download('movie_reviews')

# -------- Data Preparation --------
def load_data(test_ratio=0.2, seed=0):
    random.seed(seed)
    train_texts, train_labels, test_texts, test_labels = [], [], [], []
    for polarity in nltk.corpus.movie_reviews.categories():
        label = 0 if polarity == 'neg' else 1
        for fid in nltk.corpus.movie_reviews.fileids(polarity):
            text = nltk.corpus.movie_reviews.raw(fid)
            if random.random() < test_ratio:
                test_texts.append(text)
                test_labels.append(label)
            else:
                train_texts.append(text)
                train_labels.append(label)
    return train_texts, train_labels, test_texts, test_labels

# -------- Model Training --------
def build_and_train(train_texts, train_labels):
    # Prepare DataFrame
    train_df = pd.DataFrame({'text': train_texts, 'labels': train_labels})
    # Model arguments for fine-tuning
    model_args = {
        'overwrite_output_dir': True,
        'reprocess_input_data': True,
        'num_train_epochs': 3,
        'learning_rate': 2e-5,
        'train_batch_size': 8,
        'eval_batch_size': 32,
        'max_seq_length': 512,
        'sliding_window': True,
        'doc_stride': 128
    }
    # Initialize and train model
    model = ClassificationModel(
        model_type='bert',
        model_name='textattack/bert-base-uncased-imdb',
        num_labels=2,
        use_cuda=torch.cuda.is_available(),
        args=model_args
    )
    model.train_model(train_df)
    return model

# -------- Evaluation --------
def evaluate(model, test_texts, test_labels):
    preds, _ = model.predict(test_texts)
    correct = sum(int(p == t) for p, t in zip(preds, test_labels))
    acc = correct / len(test_labels)
    print(f"Test Accuracy: {acc:.4f}")

# -------- Main --------
if __name__ == '__main__':
    # Load data
    train_texts, train_labels, test_texts, test_labels = load_data()
    # Train model
    model = build_and_train(train_texts, train_labels)
    # Evaluate on test set
    evaluate(model, test_texts, test_labels)
