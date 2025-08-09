"""
Template implementation of BERT-based text classification using SimpleTransformers.
"""
import numpy as np
import torch
import nltk
import random
import pandas as pd
from simpletransformers.classification import ClassificationModel

# Set random seeds for reproducibility
random.seed(0)
torch.manual_seed(0)
np.random.seed(0)

# Download required NLTK data
nltk.download('movie_reviews')

# -------- Data Preparation --------
def load_movie_reviews(test_ratio=0.2, seed=0):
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

# -------- Model Building --------
def build_model(train_texts, train_labels):
    # Prepare DataFrame for SimpleTransformers
    train_df = pd.DataFrame({
        'text': train_texts,
        'labels': train_labels
    })
    # Initialize BERT classification model
    model = ClassificationModel(
        model_type='bert',
        model_name='bert-base-uncased',
        use_cuda=torch.cuda.is_available(),
        args={
            'overwrite_output_dir': True,
            'num_train_epochs': 2,
            'train_batch_size': 8,
        }
    )
    # Train the model
    model.train_model(train_df)
    return model

# -------- Prediction --------
def evaluate_model(model, test_texts, test_labels):
    # Get predictions
    preds, _ = model.predict(test_texts)
    correct = sum(int(p == t) for p, t in zip(preds, test_labels))
    accuracy = correct / len(test_labels)
    print(f"Test Accuracy: {accuracy:.4f}")

# -------- Main Execution --------
if __name__ == '__main__':
    train_texts, train_labels, test_texts, test_labels = load_movie_reviews()
    bert_model = build_model(train_texts, train_labels)
    evaluate_model(bert_model, test_texts, test_labels)
