import pandas as pd
from pathlib import Path

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# =====================
# Load Dataset
# =====================

BASE_DIR = Path(__file__).resolve().parent

dataset_path = (
    BASE_DIR
    / "preprocessing"
    / "credit_score_preprocessed.csv"
)

print(f"Dataset: {dataset_path}")

df = pd.read_csv(dataset_path)

print("Shape Dataset:", df.shape)
print("Kolom Dataset:")
print(df.columns.tolist())

# =====================
# GANTI DENGAN TARGET ASLI
# =====================

TARGET_COLUMN = "Credit_Score"

# =====================
# Pisahkan Feature & Target
# =====================

X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# =====================
# Split Data
# =====================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================
# MLflow Autolog
# =====================

mlflow.autolog()

# =====================
# Training
# =====================

with mlflow.start_run():

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        prediction
    )

    print(f"Accuracy: {accuracy:.4f}")