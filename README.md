# English-Hate-Speech-Detection

**English Hate Speech Detection Using Machine Learning and TF-IDF with Error Analysis**

## 1. Project Overview

This project develops a machine learning prototype to detect hate speech in English-language comments collected from the Threads platform.

The system performs binary text classification by categorising comments into two classes:

- Hate
- Non-Hate

The implementation uses TF-IDF feature extraction and compares three supervised machine learning algorithms against a Majority-Class baseline.

## 2. Dataset

The dataset used in this project is:

`Threads English Hate Speech Dataset Cleaned(1).xlsx`

The dataset contains the following required columns:

- `ID` – Unique identifier for each comment.
- `Cleaned Comment` – Preprocessed English comment used as model input.
- `Label` – Actual classification label (Hate or Non-Hate).

The script checks the required columns, removes rows with blank comments or labels, and validates the classification labels before model training.

**Note:** The dataset is not included in the GitHub repository. Place the Excel file in the `data` folder or directly in the project folder before running the script.

## 3. Machine Learning Models

The implementation compares four classification approaches:

1. **Majority-Class Baseline** – Uses the most frequent class as its prediction.
2. **Logistic Regression** – Supervised classification algorithm with balanced class weights.
3. **Complement Naive Bayes** – Classification algorithm suitable for text data.
4. **Linear Support Vector Machine (Linear SVM)** – Linear classification algorithm with balanced class weights.

GridSearchCV with 5-fold Stratified Cross-Validation is used to identify the best hyperparameters for the three supervised models. Macro F1-score is used as the model selection metric.

## 4. Feature Representation

The project uses a combined TF-IDF feature representation consisting of:

- **Word-level TF-IDF:** Unigram and bigram features (1, 2).
- **Character-level TF-IDF:** Character n-grams ranging from 2 to 5.

Both feature representations are combined using FeatureUnion before classification.

## 5. Experimental Setup

The dataset is divided into training and testing sets using an 80:20 stratified split.

The random state is set to 42 to support reproducibility.

Model performance is evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score

Confusion matrices and classification reports are also generated to examine the classification performance of each model.

Linear SVM error analysis is conducted to identify incorrectly classified test comments.

## 6. Project Structure

```text
English-Hate-Speech-Detection/
│
├── English_Hate_Speech_Assignment_3B.py
├── requirements.txt
├── README.md
│
├── data/
│   └── Threads English Hate Speech Dataset Cleaned(1).xlsx
│
├── results/
│   ├── 01_class_distribution.png
│   ├── 02_confusion_matrix_comparison.png
│   ├── 03_model_performance_comparison.png
│   ├── model_comparison_results.csv
│   ├── best_hyperparameters.csv
│   ├── linear_svm_error_analysis.csv
│   └── test_set_predictions.csv
│
└── saved_models/
    ├── logistic_regression.joblib
    ├── complement_naive_bayes.joblib
    ├── linear_svm.joblib
    └── majority_baseline.joblib
```

The `results` and `saved_models` folders are generated automatically when the script is executed. The dataset must be supplied separately.

## 7. Installation Requirements

Python is required to run this project.

Install the required Python libraries using:

```bash
python -m pip install -r requirements.txt
```

The required libraries are:

- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Openpyxl
- Joblib

## 8. How to Run the Project

**Step 1:** Clone or download this GitHub repository.

**Step 2:** Place the Excel dataset inside either the project folder or its `data` subfolder.

**Step 3:** Open the project folder in Visual Studio Code.

**Step 4:** Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

**Step 5:** Run the Python implementation:

```bash
python English_Hate_Speech_Assignment_3B.py
```

**Step 6:** After execution, check the `results` folder for generated evaluation outputs and the `saved_models` folder for trained model files.

## 9. Working Prototype

The Python implementation, `English_Hate_Speech_Assignment_3B.py`, provides a working prototype of the English hate speech detection workflow. It automates dataset validation, feature extraction, model training, hyperparameter optimisation, classification and performance evaluation.

The generated outputs support model comparison and error analysis, while the saved model files allow the trained classifiers to be reused.
