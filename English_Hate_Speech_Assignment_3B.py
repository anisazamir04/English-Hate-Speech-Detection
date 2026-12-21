# ============================================================
# ENGLISH HATE SPEECH DETECTION ON THREADS
# Assignment 3B: NLP Model Implementation
# Dataset: Threads English Hate Speech Dataset Cleaned(1).xlsx
# VS CODE VERSION
# ============================================================

from pathlib import Path
import warnings
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. PATHS AND SETTINGS
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# The script checks the data folder first, then the project folder.
DATASET_NAME = "Threads English Hate Speech Dataset Cleaned(1).xlsx"
possible_paths = [
    BASE_DIR / "data" / DATASET_NAME,
    BASE_DIR / DATASET_NAME,
]

FILE_PATH = next((p for p in possible_paths if p.exists()), None)

OUTPUT_DIR = BASE_DIR / "results"
MODEL_DIR = BASE_DIR / "saved_models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
LABELS = ["Hate", "Non-Hate"]

print("\n" + "=" * 65)
print(" ENGLISH HATE SPEECH DETECTION ON THREADS")
print(" Assignment 3B: NLP Model Implementation")
print("=" * 65)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------
print("\n[1/9] DATASET LOADING")

if FILE_PATH is None:
    raise FileNotFoundError(
        "\nDataset not found.\n"
        f"Expected filename: {DATASET_NAME}\n"
        f"Place it in either:\n  {BASE_DIR / 'data'}\n  {BASE_DIR}\n"
    )

print("Dataset found:", FILE_PATH)
df = pd.read_excel(FILE_PATH, engine="openpyxl")

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

required_columns = ["ID", "Cleaned Comment", "Label"]
missing = [col for col in required_columns if col not in df.columns]
if missing:
    raise ValueError(
        f"Missing required column(s): {missing}\n"
        f"Available columns: {df.columns.tolist()}"
    )

# Use cleaned comments as text input and Label as target.
df = df[required_columns].copy()
df["Cleaned Comment"] = df["Cleaned Comment"].fillna("").astype(str).str.strip()
df["Label"] = df["Label"].astype(str).str.strip()

# Remove only rows with blank text or blank labels; report the count.
before = len(df)
df = df[(df["Cleaned Comment"] != "") & (df["Label"] != "")].copy()
removed = before - len(df)
if removed:
    print(f"Blank text/label rows removed: {removed}")

expected_labels = {"Hate", "Non-Hate"}
actual_labels = set(df["Label"].unique())
if actual_labels != expected_labels:
    raise ValueError(
        f"Expected labels {expected_labels}, but found {actual_labels}. "
        "Check the Label column before training."
    )

print("\nFinal dataset shape:", df.shape)
print("\nLabel distribution:")
print(df["Label"].value_counts())
print("\nMissing values:")
print(df.isna().sum())

# Dataset distribution chart
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Label", order=LABELS)
plt.title("Class Distribution in Threads Hate Speech Dataset")
plt.xlabel("Class")
plt.ylabel("Number of comments")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_class_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------
# 3. TRAIN-TEST SPLIT
# ------------------------------------------------------------
print("\n[2/9] TRAIN-TEST SPLIT")

X = df["Cleaned Comment"]
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("\nTraining labels:\n", y_train.value_counts())
print("\nTesting labels:\n", y_test.value_counts())

# ------------------------------------------------------------
# 4. TF-IDF FEATURE EXTRACTION
# ------------------------------------------------------------
print("\n[3/9] PREPARING WORD + CHARACTER TF-IDF")

feature_extractor = FeatureUnion([
    ("word_tfidf", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=30000,
        sublinear_tf=True
    )),
    ("char_tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=2,
        max_features=30000,
        sublinear_tf=True
    ))
])

# ------------------------------------------------------------
# 5. BASELINE MODEL
# ------------------------------------------------------------
print("\n[4/9] MAJORITY-CLASS BASELINE")

baseline = Pipeline([
    ("features", feature_extractor),
    ("classifier", DummyClassifier(strategy="most_frequent"))
])
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

# ------------------------------------------------------------
# 6. MODEL TRAINING AND HYPERPARAMETER TUNING
# ------------------------------------------------------------
print("\n[5/9] MODEL TRAINING WITH 5-FOLD GRID SEARCH")

model_configs = {
    "Logistic Regression": (
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        {"classifier__C": [0.1, 1, 10]}
    ),
    "Complement Naive Bayes": (
        ComplementNB(),
        {"classifier__alpha": [0.1, 0.5, 1.0]}
    ),
    "Linear SVM": (
        LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        {"classifier__C": [0.1, 1, 10]}
    )
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

trained_models = {}
best_parameters = {}
predictions = {"Majority Baseline": baseline_pred}

for model_name, (classifier, param_grid) in model_configs.items():
    print(f"\nTraining {model_name} ...")
    pipeline = Pipeline([
        ("features", feature_extractor),
        ("classifier", classifier)
    ])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    trained_models[model_name] = best_model
    best_parameters[model_name] = search.best_params_
    predictions[model_name] = best_model.predict(X_test)

    safe_name = model_name.lower().replace(" ", "_")
    joblib.dump(best_model, MODEL_DIR / f"{safe_name}.joblib")

    print("Best CV macro F1:", round(search.best_score_, 4))
    print("Best parameters:", search.best_params_)

# Save baseline too
joblib.dump(baseline, MODEL_DIR / "majority_baseline.joblib")

# ------------------------------------------------------------
# 7. EVALUATION
# ------------------------------------------------------------
print("\n[6/9] MODEL EVALUATION")

results = []
for model_name, y_pred in predictions.items():
    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (Macro)": precision_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Recall (Macro)": recall_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "F1-Score (Macro)": f1_score(
            y_test, y_pred, average="macro", zero_division=0
        )
    })

results_df = pd.DataFrame(results).sort_values(
    "F1-Score (Macro)", ascending=False
)
results_df.to_csv(OUTPUT_DIR / "model_comparison_results.csv", index=False)
pd.DataFrame([
    {"Model": name, "Best Parameters": str(params)}
    for name, params in best_parameters.items()
]).to_csv(OUTPUT_DIR / "best_hyperparameters.csv", index=False)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

for model_name, y_pred in predictions.items():
    print(f"\n--- {model_name}: Classification Report ---")
    print(classification_report(
        y_test, y_pred, labels=LABELS, zero_division=0
    ))

# ------------------------------------------------------------
# 8. CONFUSION MATRIX AND PERFORMANCE GRAPHS
# ------------------------------------------------------------
print("\n[7/9] GENERATING GRAPHS")

model_order = [
    "Majority Baseline",
    "Logistic Regression",
    "Complement Naive Bayes",
    "Linear SVM"
]

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for ax, model_name in zip(axes.flat, model_order):
    cm = confusion_matrix(y_test, predictions[model_name], labels=LABELS)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=LABELS, yticklabels=LABELS, ax=ax
    )
    ax.set_title(model_name)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")

fig.suptitle("Confusion Matrix Comparison", fontsize=16, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
cm_path = OUTPUT_DIR / "02_confusion_matrix_comparison.png"
plt.savefig(cm_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

# Performance comparison graph
metric_columns = [
    "Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"
]
plot_df = results_df.set_index("Model")[metric_columns]
ax = plot_df.plot(kind="bar", figsize=(12, 6), ylim=(0, 1), rot=15)
ax.set_title("Model Performance Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("Model")
ax.legend(loc="lower right")
plt.tight_layout()
performance_path = OUTPUT_DIR / "03_model_performance_comparison.png"
plt.savefig(performance_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# ------------------------------------------------------------
# 9. ERROR ANALYSIS FOR LINEAR SVM
# ------------------------------------------------------------
print("\n[8/9] LINEAR SVM ERROR ANALYSIS")

svm_pred = predictions["Linear SVM"]
error_df = pd.DataFrame({
    "Cleaned Comment": X_test.reset_index(drop=True),
    "Actual Label": y_test.reset_index(drop=True),
    "Predicted Label": pd.Series(svm_pred)
})
error_df = error_df[error_df["Actual Label"] != error_df["Predicted Label"]]
error_df.to_csv(OUTPUT_DIR / "linear_svm_error_analysis.csv", index=False)

print("Number of Linear SVM errors:", len(error_df))
if len(error_df):
    print(error_df.head(10).to_string(index=False))
else:
    print("No classification errors on the test set.")

# Save test predictions for review
prediction_df = pd.DataFrame({
    "Cleaned Comment": X_test.reset_index(drop=True),
    "Actual Label": y_test.reset_index(drop=True)
})
for model_name, y_pred in predictions.items():
    prediction_df[model_name] = y_pred
prediction_df.to_csv(OUTPUT_DIR / "test_set_predictions.csv", index=False)

# ------------------------------------------------------------
# 10. SUMMARY
# ------------------------------------------------------------
print("\n[9/9] COMPLETED")
print("\nOutput folder:", OUTPUT_DIR)
print("Saved models folder:", MODEL_DIR)
print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(" -", path.name)

print("\nAll processes completed successfully.")
print("Confusion Matrix:", cm_path)
print("Performance Graph:", performance_path)
