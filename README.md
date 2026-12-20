# Detecting Hate Speech in English-Language Comments on Threads: Model Comparison and Error Analysis

## Project Overview

This project focuses on detecting hate speech in English-language comments collected from Threads using supervised machine learning techniques. It implements a binary text classification system to distinguish between **Hate** and **Non-Hate** comments.

The project compares three machine learning classifiers: Logistic Regression, Complement Naive Bayes and Linear Support Vector Machine (SVM). A Majority-Class baseline is also included to provide a reference for evaluating the classification performance.

The implementation uses a combined word-level and character-level Term Frequency–Inverse Document Frequency (TF-IDF) representation. Model performance is evaluated using accuracy, precision, recall and F1-score, followed by confusion matrix analysis and examination of classification errors.

## Research Objectives

1. To implement a TF-IDF-based machine learning classification pipeline for detecting hate speech in English Threads comments.
2. To evaluate and compare the performance of Logistic Regression, Complement Naive Bayes and Linear SVM against a Majority-Class baseline.
3. To analyse classification errors and identify the strengths and limitations of the evaluated models.

## Dataset

The dataset consists of **1,427 English-language comments** collected from Threads.

| Label | Number of Comments | Percentage |
|---|---:|---:|
| Hate | 394 | 27.61% |
| Non-Hate | 1,033 | 72.39% |
| **Total** | **1,427** | **100%** |

The dataset contains the following columns:

- `ID`: Unique identifier for each comment.
- `Original Comment`: Original text collected from Threads.
- `Cleaned Comment`: Preprocessed text used for classification.
- `Label`: Manually assigned classification label (Hate or Non-Hate).

The `Cleaned Comment` column is used as the input for the classification pipeline.

**Note:** The dataset is not necessarily included in this repository. Ensure that you have the necessary permission before sharing the original dataset publicly.

## Methodology

### 1. Data Preparation

The dataset is loaded and checked before model development. A stratified 80:20 train-test split is applied using `random_state=42` to maintain the class distribution across both subsets.

- Training set: 1,141 comments
- Testing set: 286 comments

### 2. Feature Representation

A combined TF-IDF approach is used to represent the text numerically.

- **Word-level TF-IDF:** Uses unigrams and bigrams (`ngram_range=(1, 2)`).
- **Character-level TF-IDF:** Uses character n-grams ranging from 3 to 5 characters (`ngram_range=(3, 5)`).

The combined representation produces **68,954 features**. TF-IDF vectorisation is incorporated into the model pipelines to ensure that feature fitting takes place within the training folds during cross-validation.

### 3. Machine Learning Models

Four classification approaches are evaluated:

| Model | Description |
|---|---|
| Majority-Class Baseline | Predicts the most frequent class in the training data. |
| Logistic Regression | Linear classification algorithm for binary text classification. |
| Complement Naive Bayes | Probabilistic classifier suitable for imbalanced text classification tasks. |
| Linear SVM | Linear Support Vector Machine used to classify text based on learned decision boundaries. |

### 4. Hyperparameter Tuning

GridSearchCV with 5-fold StratifiedKFold cross-validation is used to identify suitable hyperparameters for each machine learning model.

The optimisation metric is the F1-score of the Hate class.

| Model | Parameter | Search Values | Best Parameter |
|---|---|---|---|
| Logistic Regression | C | 0.1, 1, 10, 100 | 100 |
| Complement Naive Bayes | alpha | 0.01, 0.1, 1, 10 | 0.01 |
| Linear SVM | C | 0.1, 1, 10 | 10 |

## Experimental Results

The following results are obtained from the held-out test set of 286 comments.

| Model | Accuracy | Hate Precision | Hate Recall | Hate F1-score |
|---|---:|---:|---:|---:|
| Majority-Class Baseline | 72.38% | 0.000 | 0.000 | 0.000 |
| Logistic Regression | **88.11%** | **0.881** | 0.658 | **0.754** |
| Complement Naive Bayes | 86.71% | 0.806 | **0.684** | 0.740 |
| Linear SVM | 87.06% | 0.828 | 0.671 | 0.741 |

Logistic Regression achieves the highest test accuracy, Hate-class precision and Hate-class F1-score among the evaluated models. Complement Naive Bayes obtains the highest Hate-class recall, indicating that it identifies a larger proportion of actual Hate comments.

These results demonstrate differences in the classification performance of the evaluated models, particularly in their ability to identify the minority Hate class.

## Error Analysis

Classification errors are examined using the Linear SVM model.

The analysis identifies two types of classification errors:

- **False Negative (FN):** An actual Hate comment incorrectly predicted as Non-Hate.
- **False Positive (FP):** An actual Non-Hate comment incorrectly predicted as Hate.

The Linear SVM produces:

| Error Type | Number of Comments |
|---|---:|
| False Negatives | 26 |
| False Positives | 11 |
| **Total Misclassified** | **37** |

The error analysis output is used to examine misclassified comments and understand the limitations of the classification model.

## Technologies and Libraries

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Joblib / Pickle (for model persistence, depending on the implementation)

## Project Structure

The repository may contain the following files and outputs:

```text
English-Hate-Speech-Detection/
│
├── threadcomment.py
├── README.md
├── requirements.txt
│
├── linear_svm_error_analysis.csv
├── model_comparison_results.csv
├── confusion_matrix.png
│
├── majority_class_classifier_pipeline.pkl
├── logistic_regression_pipeline.pkl
├── complement_naive_bayes_pipeline.pkl
└── linear_svm_pipeline.pkl
```

*The structure above represents the intended repository organisation. File names should match the actual files uploaded to the repository.*

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/anisazamir04/English-Hate-Speech-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd English-Hate-Speech-Detection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Place the dataset file in the project directory and ensure that its filename and location match the path specified in `threadcomment.py`.

### 5. Run the Python Script

```bash
python threadcomment.py
```

The script executes the classification workflow, including dataset loading, feature extraction, model training, hyperparameter tuning and model evaluation. It also generates the relevant evaluation outputs and saves the trained model pipelines, depending on the configured output paths.

## Working Prototype

The implementation serves as a working prototype for binary hate speech classification. It also allows users to test new English comments and obtain predicted labels of Hate or Non-Hate using the trained classification model.

Predictions from new comments are intended for demonstration purposes and should not be treated as definitive assessments of harmful language.

## Limitations

The classification system is developed using a specific collection of English-language Threads comments. Its performance may differ when applied to other social media platforms, datasets or language varieties. The system also relies on the quality and consistency of the dataset labels and preprocessing procedures.

The model should therefore be regarded as an experimental classification prototype rather than a fully reliable hate speech moderation system.

## Author

**Group F – STINK3114 Natural Language Processing**

**Project:** English Hate Speech Detection on Threads
