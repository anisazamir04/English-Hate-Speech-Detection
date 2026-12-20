# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

import os
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    make_scorer
)

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC


# ============================================================
# STEP 2: CONFIGURATION
# ============================================================

print("\n================================================")
print("ENGLISH HATE SPEECH DETECTION")
print("================================================")

FILE_PATH = "Threads English Hate Speech Dataset.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

LABELS = ["Hate", "Non-Hate"]

OUTPUT_DIR = "results"
MODEL_DIR = "saved_models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# STEP 3: LOAD DATASET
# ============================================================

print("\n===== DATASET LOADING =====")

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {FILE_PATH}"
    )

df = pd.read_csv(FILE_PATH)

print("\nDataset Shape:")
print(df.shape)

print("\nOriginal Column Names:")
print(df.columns.tolist())

# Required dataset columns
required_columns = [
    "ID",
    "Original Comment",
    "Cleaned Comment",
    "Label"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

# Retain only the four required columns
df = df[required_columns].copy()

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nFinal Dataset Columns:")
print(df.columns.tolist())

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Information:")
df.info()


# ============================================================
# STEP 4: DATA VALIDATION
# ============================================================

print("\n===== DATA VALIDATION =====")

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

if df.isnull().any().any():
    raise ValueError(
        "Missing values detected. Please inspect the dataset."
    )

# Duplicate records
duplicate_count = df.duplicated().sum()

print("\nDuplicate Records:")
print("Duplicate rows:", duplicate_count)

if duplicate_count > 0:
    raise ValueError(
        "Duplicate records detected. "
        "Please resolve them before training."
    )

# Duplicate IDs
duplicate_ids = df["ID"].duplicated().sum()

print("\nDuplicate IDs:")
print(duplicate_ids)

if duplicate_ids > 0:
    raise ValueError(
        "Duplicate IDs detected."
    )

# Empty cleaned comments
empty_comments = (
    df["Cleaned Comment"]
    .astype(str)
    .str.strip()
    .eq("")
    .sum()
)

print("\nEmpty Cleaned Comments:")
print(empty_comments)

if empty_comments > 0:
    raise ValueError(
        "Empty cleaned comments detected."
    )

# Label validation
expected_labels = {"Hate", "Non-Hate"}
actual_labels = set(df["Label"].unique())

print("\nUnique Labels:")
print(actual_labels)

if actual_labels != expected_labels:
    raise ValueError(
        f"Unexpected labels found: {actual_labels}"
    )

# Label distribution
print("\nLabel Distribution:")
print(df["Label"].value_counts())

print("\nLabel Percentages:")
print(
    (df["Label"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\n===== DATA VALIDATION COMPLETED =====")


# ============================================================
# STEP 5: DATA PREPARATION
# ============================================================

print("\n===== DATA PREPARATION =====")

X = df["Cleaned Comment"].astype(str)
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n===== TRAIN-TEST SPLIT =====")

print("Total Samples:", len(df))
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("\nTraining Label Distribution:")
print(y_train.value_counts())

print("\nTesting Label Distribution:")
print(y_test.value_counts())

# Verify expected split
assert len(X_train) == 1141
assert len(X_test) == 286

assert y_train.value_counts()["Hate"] == 315
assert y_train.value_counts()["Non-Hate"] == 826

assert y_test.value_counts()["Hate"] == 79
assert y_test.value_counts()["Non-Hate"] == 207

print("\nExpected stratified split verified.")

print("\n===== DATA PREPARATION COMPLETED =====")


# ============================================================
# STEP 6: COMBINED TF-IDF FEATURE EXTRACTION
# ============================================================

print("\n===== TF-IDF FEATURE EXTRACTION SETUP =====")

def create_feature_union():

    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2)
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5)
    )

    combined_tfidf = FeatureUnion([
        ("word", word_tfidf),
        ("char", char_tfidf)
    ])

    return combined_tfidf


print("Word-level TF-IDF: Unigrams and Bigrams")
print("Character-level TF-IDF: 3-grams to 5-grams")
print("Feature extraction will be fitted within each training fold.")


# ============================================================
# STEP 7: CROSS-VALIDATION CONFIGURATION
# ============================================================

print("\n===== CROSS-VALIDATION SETUP =====")

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

hate_f1_scorer = make_scorer(
    f1_score,
    pos_label="Hate",
    zero_division=0
)

print("Cross-validation: 5-fold StratifiedKFold")
print("Scoring Metric: Hate-class F1-score")


# ============================================================
# STEP 8: MODEL CONFIGURATION
# ============================================================

print("\n===== MODEL CONFIGURATION =====")

# Each model receives its own TF-IDF transformer.
# This avoids sharing a fitted transformer between pipelines.

model_configurations = {

    "Logistic Regression": {
        "pipeline": Pipeline([
            ("features", create_feature_union()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]),

        "parameters": {
            "classifier__C": [0.1, 1, 10, 100]
        }
    },

    "Complement Naive Bayes": {
        "pipeline": Pipeline([
            ("features", create_feature_union()),
            ("classifier", ComplementNB())
        ]),

        "parameters": {
            "classifier__alpha": [0.01, 0.1, 1, 10]
        }
    },

    "Linear SVM": {
        "pipeline": Pipeline([
            ("features", create_feature_union()),
            ("classifier", LinearSVC(
                random_state=RANDOM_STATE
            ))
        ]),

        "parameters": {
            "classifier__C": [0.1, 1, 10]
        }
    }
}


# ============================================================
# STEP 9: MAJORITY-CLASS BASELINE
# ============================================================

print("\n===== MAJORITY-CLASS BASELINE =====")

baseline_model = DummyClassifier(
    strategy="most_frequent"
)

baseline_model.fit(
    X_train.to_numpy().reshape(-1, 1),
    y_train
)

print("Majority-Class Classifier training completed.")


# ============================================================
# STEP 10: GRIDSEARCHCV MODEL TRAINING
# ============================================================

print("\n===== GRIDSEARCHCV MODEL TRAINING =====")

trained_models = {
    "Majority-Class Classifier": baseline_model
}

best_parameters = {}

for model_name, configuration in model_configurations.items():

    print(f"\n===== {model_name} =====")

    grid_search = GridSearchCV(
        estimator=configuration["pipeline"],
        param_grid=configuration["parameters"],
        scoring=hate_f1_scorer,
        cv=cv_strategy,
        refit=True,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    trained_models[model_name] = grid_search.best_estimator_

    best_parameters[model_name] = grid_search.best_params_

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print(
        "Best Cross-Validation Hate F1:",
        round(grid_search.best_score_, 4)
    )

print("\n===== ALL MODEL TRAINING COMPLETED =====")


# ============================================================
# STEP 11: TF-IDF FEATURE COUNT
# ============================================================

print("\n===== TF-IDF FEATURE COUNT =====")

# Use the fitted feature extractor from the selected
# Linear SVM pipeline.

svm_pipeline = trained_models["Linear SVM"]

fitted_features = svm_pipeline.named_steps["features"]

feature_count = len(
    fitted_features.get_feature_names_out()
)

print("Total Combined TF-IDF Features:", feature_count)


# ============================================================
# STEP 12: MODEL EVALUATION
# ============================================================

print("\n===== MODEL EVALUATION =====")

results = []
confusion_matrices = {}

for model_name, model in trained_models.items():

    if model_name == "Majority-Class Classifier":
        y_pred = model.predict(
            X_test.to_numpy().reshape(-1, 1)
        )
    else:
        y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        pos_label="Hate",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label="Hate",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label="Hate",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=LABELS
    )

    confusion_matrices[model_name] = cm

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    print(f"\n===== {model_name} =====")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )


# Save model comparison
results_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "Model Comparison Results.csv"),
    index=False,
    encoding="utf-8-sig"
)

# Save best hyperparameters
hyperparameter_df = pd.DataFrame([
    {
        "Model": model_name,
        "Best Parameters": str(parameters)
    }
    for model_name, parameters in best_parameters.items()
])

hyperparameter_df.to_csv(
    os.path.join(OUTPUT_DIR, "Best Hyperparameters.csv"),
    index=False,
    encoding="utf-8-sig"
)

print("\nModel evaluation results exported.")


# ============================================================
# STEP 13: CONFUSION MATRIX VISUALIZATION
# ============================================================

print("\n===== CONFUSION MATRIX VISUALIZATION =====")

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 10)
)

axes = axes.flatten()

for index, (model_name, cm) in enumerate(
    confusion_matrices.items()
):

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        ax=axes[index]
    )

    axes[index].set_title(model_name)
    axes[index].set_xlabel("Predicted Label")
    axes[index].set_ylabel("Actual Label")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Confusion Matrix Comparison.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Confusion matrix visualisation completed.")


# ============================================================
# STEP 14: LINEAR SVM ERROR ANALYSIS
# ============================================================

print("\n===== LINEAR SVM ERROR ANALYSIS =====")

svm_model = trained_models["Linear SVM"]

y_pred_svm = svm_model.predict(X_test)

error_analysis_df = df.loc[X_test.index].copy()

error_analysis_df["Actual Label"] = y_test
error_analysis_df["Predicted Label"] = y_pred_svm

error_analysis_df["Error Type"] = np.where(
    (error_analysis_df["Actual Label"] == "Hate") &
    (error_analysis_df["Predicted Label"] == "Non-Hate"),

    "False Negative",

    np.where(
        (error_analysis_df["Actual Label"] == "Non-Hate") &
        (error_analysis_df["Predicted Label"] == "Hate"),

        "False Positive",
        "Correct"
    )
)

errors_df = error_analysis_df[
    error_analysis_df["Error Type"] != "Correct"
].copy()

print("\nError Distribution:")
print(errors_df["Error Type"].value_counts())

print("\nTotal Misclassified Comments:", len(errors_df))

print("\n===== MISCLASSIFIED COMMENTS =====")

print(
    errors_df[
        [
            "ID",
            "Original Comment",
            "Cleaned Comment",
            "Actual Label",
            "Predicted Label",
            "Error Type"
        ]
    ].to_string(index=False)
)

print("\n===== ERROR ANALYSIS COMPLETED =====")


# ============================================================
# STEP 15: EXPORT ERROR ANALYSIS
# ============================================================

print("\n===== EXPORTING ERROR ANALYSIS =====")

errors_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Linear SVM Error Analysis.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

print("Error analysis exported successfully.")


# ============================================================
# STEP 16: SAVE TRAINED MODEL PIPELINES
# ============================================================

print("\n===== SAVING FINAL MODEL PIPELINES =====")

for model_name, model in trained_models.items():

    filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        + "_pipeline.pkl"
    )

    joblib.dump(
        model,
        os.path.join(MODEL_DIR, filename)
    )

    print(f"{model_name} saved: {filename}")


# Save all models together
joblib.dump(
    trained_models,
    os.path.join(MODEL_DIR, "all_trained_models.pkl")
)

print("\nAll final model pipelines saved successfully.")


# ============================================================
# STEP 17: TEST NEW COMMENTS
# ============================================================

print("\n===== NEW COMMENT PREDICTION =====")

# This cleaning function removes punctuation and symbols
# while retaining letters, numbers and whitespace.
# Confirm that it matches the preprocessing used to create
# the dataset's Cleaned Comment column.

def clean_new_comment(comment):

    comment = comment.lower()

    # Remove punctuation and symbols
    comment = re.sub(r"[^\w\s]", "", comment)

    # Normalize whitespace
    comment = re.sub(r"\s+", " ", comment)

    return comment.strip()


new_comments = [
    "People from this community deserve respect.",
    "I hate these people and they should not be allowed here.",
    "Everyone deserves equal rights and treatment."
]

cleaned_comments = [
    clean_new_comment(comment)
    for comment in new_comments
]

# Use the complete Linear SVM pipeline.
# The pipeline automatically applies TF-IDF.

predictions = svm_model.predict(cleaned_comments)

print("\n===== NEW COMMENT PREDICTION RESULTS =====")

for original, cleaned, prediction in zip(
    new_comments,
    cleaned_comments,
    predictions
):

    print("\nOriginal Comment:", original)
    print("Cleaned Comment:", cleaned)
    print("Predicted Label:", prediction)


# ============================================================
# STEP 18: FINAL SUMMARY
# ============================================================

print("\n================================================")
print("EXPERIMENT COMPLETED")
print("================================================")

print("Total Dataset Samples:", len(df))
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("Combined TF-IDF Features:", feature_count)

print("\nFinal Model Comparison:")
print(results_df.to_string(index=False))

print("\nBest Hyperparameters:")
for model_name, parameters in best_parameters.items():
    print(model_name, ":", parameters)

print("\nOutput folders:")
print("Results:", OUTPUT_DIR)
print("Saved Models:", MODEL_DIR)

print("\nAll processes completed successfully.")
