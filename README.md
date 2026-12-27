# Fake News Detection Using BERT

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)


An NLP and machine learning project for binary classification of English news articles as **Fake** or **Real**.

The project fine-tunes `bert-base-uncased` using Hugging Face Transformers and compares its performance against a traditional machine learning baseline: TF-IDF + Logistic Regression.

The main focus is on the complete machine learning workflow, including data preparation, preprocessing, model training, evaluation, and error analysis.

## Project Workflow

The project follows these main steps:

1. Load the news dataset from Hugging Face.
2. Combine article titles and text.
3. Clean text by removing Reuters tags and URLs.
4. Remove exact duplicate articles, including duplicates across dataset splits.
5. Analyze and prepare the dataset for training.
6. Train a TF-IDF + Logistic Regression baseline.
7. Fine-tune BERT using Hugging Face Transformers.
8. Evaluate both models and analyze classification errors.

## Dataset

**Source:** [GonzaloA/fake_news](https://huggingface.co/datasets/GonzaloA/fake_news)

- Language: English
- Task: Binary text classification
- Label 0: Fake news
- Label 1: Real news

The dataset was cleaned and deduplicated before model training.

| Dataset Split | Number of Articles |
|---|---:|
| Training | 24,347 |
| Validation | 8,115 |
| Testing | 8,117 |

## Model Training

Two approaches were evaluated:

**1. Baseline Model**
- TF-IDF feature extraction
- Logistic Regression
- Maximum 50,000 features
- Unigrams and bigrams

**2. Fine-tuned BERT**
- Pretrained model: `bert-base-uncased`
- Framework: Hugging Face Transformers
- Epochs: 2
- Learning rate: 2e-5
- Batch size: 16
- Weight decay: 0.01
- Maximum sequence length: 256 tokens
- Random seed: 42
- Training environment: Google Colab with NVIDIA T4 GPU

## Results

Evaluation was performed on the held-out test set containing 8,117 articles.

| Metric | TF-IDF + LR | BERT |
|---|---:|---:|
| Accuracy | 96.69% | 98.87% |
| Fake Precision | 96.26% | 98.68% |
| Fake Recall | 96.64% | 98.89% |
| Fake F1 | 96.45% | 98.78% |
| Real Precision | 97.06% | 99.03% |
| Real Recall | 96.72% | 98.85% |
| Real F1 | 96.89% | 98.94% |

BERT achieved higher performance than the TF-IDF + Logistic Regression baseline across the reported metrics.

### Confusion Matrix

The BERT model produced 92 classification errors:

- 42 fake articles were predicted as real.
- 50 real articles were predicted as fake.

![BERT Confusion Matrix](results/confusion_matrix.png)

### Model Comparison

![Model Performance Comparison](results/model_comparison.png)

## Near-Duplicate Analysis

A TF-IDF cosine similarity check was performed to identify potentially similar articles across the training and test sets.

- 139 test articles (1.7%) had a similarity score of 0.90 or higher with at least one training article.
- After excluding these articles, BERT accuracy was 98.86%.
- Baseline accuracy was 96.68%.

This check provides an additional similarity-based evaluation, but it does not guarantee the complete absence of data leakage.

## Error Analysis

The project also examines misclassified articles to better understand model behavior.

The analysis includes:
- Incorrect predictions.
- Prediction confidence.
- Article text length.
- Examples of high-confidence classification errors.

## How to Run

1. Open `notebooks/fake_news_bert.ipynb` in Google Colab.
2. Select a GPU runtime (T4 recommended).
3. Run all notebook cells.
4. Review the training outputs, evaluation metrics, and error analysis.

To install the required libraries in another environment:

```bash
pip install -r requirements.txt
```

## Project Structure

```text
fake-news-detection-bert/
│
├── notebooks/
│   └── fake_news_bert.ipynb
│
├── results/
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   ├── results.json
│   └── error_analysis.csv
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Limitations

- The model learns patterns and writing styles present in the training dataset; it does not verify the factual accuracy of news articles.
- Performance may decrease when applied to different news sources, topics, or time periods.
- The model supports English text only.
- The maximum input length is 256 tokens, so parts of longer articles may be truncated.
- The reported evaluation results are based on the selected dataset and should not be interpreted as general real-world news verification performance.

## Future Improvements

- Evaluate the models on an independent external news dataset.
- Explore Arabic news classification using AraBERT.
- Improve model interpretability and error analysis.
- Investigate more advanced methods for detecting near-duplicate articles.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Google Colab
 
 
 
 
 
 
 
 
 
