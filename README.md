# NLP Project Collection

This repository aggregates multiple Natural Language Processing (NLP) exercises and assignments, including GloVe+LSTM implementations, tonal rhythm analysis, and three course assignments. Each subdirectory is self-contained with usage instructions and requirement files.

## Directory Structure

# ```
├── Glove_LSTM_practice/       # GloVe embeddings and LSTM text classification example
├── NLP_RAG_PingZe/            # Tonal rhythm (平仄) analysis with RAG example
├── NLPCourse_Assignment1/     # Assignment 1: Naive Bayes classifier
├── NLPCourse_Assignment2/     # Assignment 2: Embedding+MLP and PyTorch examples
└── NLPCourse_Assignment3/     # Assignment 3: BERT fine-tuning example
``` 

### Project Overviews

1. **Glove_LSTM_practice**
   - `data/glove.6B.100d.txt`: Pre-trained 100-dimensional GloVe embeddings. Large file; consider using [official download](https://nlp.stanford.edu/projects/glove/) or Git LFS.
   - `src/glove_lstm_grid.py`: Text classification using Keras LSTM with Grid Search.
   - `requirements.txt`: Dependencies include `tensorflow`, `scikit-learn`, etc.

2. **NLP_RAG_PingZe**
   - Tonal rhythm (平仄) analysis workflow, including data extraction, word lists, and sample output images.
   - `data/pingze.json`, `data/html/*.txt`, `data/word_list/*.txt`: Raw data and word list files.
   - `src/classifying.py`, `src/extracting.py`: Modules for classification and data extraction.

3. **NLPCourse_Assignment1**
   - Implementation of a Naive Bayes classifier.
   - `src/naive_bayes_85.py`, `src/naive_bayes_template.py`.
   - `requirements.txt`: Dependencies include `numpy`, `pandas`.

4. **NLPCourse_Assignment2**
   - Embedding + MLP and PyTorch example scripts.
   - `src/embedding_mlp_grid.py`, `src/embedding_mlp_template.py`, `src/pytorch_grid.py`, `src/pytorch_template.py`.

5. **NLPCourse_Assignment3**
   - BERT fine-tuning and inference examples.
   - `src/bert_final.py`, `src/bert_template.py`.

## Quick Start

```powershell
# Create and activate a virtual environment in each subdirectory
cd Glove_LSTM_practice
python -m venv .venv; .\.venv\Scripts\activate
pip install -r requirements.txt
# Download and prepare GloVe data
# Repeat for other projects in their respective folders
``` 

## Notes

* The file `Glove_LSTM_practice/data/glove.6B.100d.txt` is several hundred MB. Consider using Git LFS or external download.
* Each subproject has its own `requirements.txt`. Install the specified package versions.
* For more details, refer to the `README.md` in each subdirectory.
