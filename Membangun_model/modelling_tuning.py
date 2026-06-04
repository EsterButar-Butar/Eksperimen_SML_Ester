from pathlib import Path
import pandas as pd

import mlflow
import mlflow.sklearn

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# ======================
# MLflow Server
# ======================

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# ======================
# Load Dataset
# ======================

BASE_DIR = Path(__file__).resolve().parent

dataset_path = (
    BASE_DIR
    / "preprocessing"
    / "credit_score_preprocessed.csv"
)

df = pd.read_csv(dataset_path)

# ======================
# Target
# ======================

TARGET_COLUMN = "Credit_Score"

X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# ======================
# Split Data
# ======================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================
# Hyperparameter Tuning
# ======================

param_grid = {
    "n_estimators": [50,100],
    "max_depth": [5,10]
}

grid = GridSearchCV(
    RandomForestClassifier(
        random_state=42
    ),
    param_grid,
    cv=3,
    n_jobs=-1
)

grid.fit(X_train,y_train)

best_model = grid.best_estimator_

prediction = best_model.predict(X_test)

# ======================
# Metrics
# ======================

accuracy = accuracy_score(
    y_test,
    prediction
)

precision = precision_score(
    y_test,
    prediction,
    average="weighted"
)

recall = recall_score(
    y_test,
    prediction,
    average="weighted"
)

# ======================
# Classification Report
# ======================

report = classification_report(
    y_test,
    prediction
)

with open(
    "classification_report.txt",
    "w"
) as f:
    f.write(report)

# ======================
# Confusion Matrix
# ======================

cm = confusion_matrix(
    y_test,
    prediction
)

plt.figure(figsize=(8,6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.title("Confusion Matrix")
plt.savefig(
    "confusion_matrix.png"
)

# ======================
# Manual Logging
# ======================

with mlflow.start_run():

    mlflow.log_param(
        "n_estimators",
        best_model.n_estimators
    )

    mlflow.log_param(
        "max_depth",
        best_model.max_depth
    )

    mlflow.log_metric(
        "accuracy",
        accuracy
    )

    mlflow.log_metric(
        "precision",
        precision
    )

    mlflow.log_metric(
        "recall",
        recall
    )

    mlflow.sklearn.log_model(
        best_model,
        "model"
    )

    mlflow.log_artifact(
        "classification_report.txt"
    )

    mlflow.log_artifact(
        "confusion_matrix.png"
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall : {recall:.4f}")