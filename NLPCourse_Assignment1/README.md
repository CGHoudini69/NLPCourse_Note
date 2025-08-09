# Naive Bayes Text Classifier

This repository contains implementations of a Naive Bayes classifier for sentiment analysis on the NLTK movie reviews dataset.

## Files

- `naive_bayes_template.py`: A clean, minimal template implementation of a Naive Bayes classifier.
- `naive_bayes_85.py`: An enhanced pipeline achieving >0.85 accuracy with stopword removal, bigrams, low-frequency filtering, and top-3000 feature selection.
- `requirements.txt`: Python dependencies.

## Usage

1. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

2. Run template classifier:

   ```powershell
   python naive_bayes_template.py
   ```

3. Run high-accuracy classifier:

   ```powershell
   python naive_bayes_85.py
   ```

## Pipeline Overview

1. Load and split the NLTK movie reviews dataset
2. Lowercase tokens
3. Remove stopwords (in `naive_bayes_85.py`)
4. Filter out tokens below a frequency threshold (>=2)
5. Add bigram features
6. Select top 3000 features by frequency
7. Train Naive Bayes with Laplace smoothing
8. Evaluate accuracy

## Results

- `naive_bayes_template.py` accuracy: approximately 0.80
- `naive_bayes_85.py` accuracy: >0.85
