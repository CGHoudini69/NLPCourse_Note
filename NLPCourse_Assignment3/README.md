# BERT Text Classification

This repository provides a BERT-based text classification solution on the NLTK movie reviews dataset, organized into template and final versions.

## Structure

```
NLPCourse_Assignment3/
├── .gitignore
├── src
│   ├── bert_template.py    # BERT + SimpleTransformers minimal template
│   ├── bert_final.py       # Final fine-tuned BERT model for submission
│   └── bert_train_log.txt  # Latest training accuracy output
└── README.md
```

## Requirements

- torch
- numpy
- nltk
- pandas
- simpletransformers

Install dependencies:

```powershell
pip install torch numpy nltk pandas simpletransformers
```

## Files

- **bert_template.py**: 
  - 數據準備：讀取並分割 IMDb 影評文本。
  - 模型初始化：使用 `bert-base-uncased`，固定訓練參數 (epoch=2, batch=8)。
  - 訓練並輸出準確率。

- **bert_final.py**: 
  - 數據準備：同模板版本。
  - 模型初始化：使用 `textattack/bert-base-uncased-imdb` 的預訓練模型。
  - 訓練參數：epoch=3、lr=2e-5、max_seq_length=512 等。
  - 輸出最終測試集準確率。

- **bert_train_log.txt**: 最新一次模型測試集準確率記錄。

## Program Flow (bert_final.py)

1. Load and split NLTK movie reviews into training and test sets using `load_data()`.
2. Create a pandas DataFrame with columns `text` and `labels` for training.
3. Set fine-tuning parameters in `model_args` and initialize a BERT `ClassificationModel` with `textattack/bert-base-uncased-imdb`.
4. Train the model on the training DataFrame.
5. Predict labels on the test set and compute overall accuracy, printed at the end.

## Usage

```powershell
# 模板版
python src/bert_template.py

# 最終版
python src/bert_final.py
```
