"""
Train a simple classifier that predicts diabetes risk (at_risk_diabetes: 0/1)
from basic health measurements.

Run:  python ml/train_model.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent.parent / "data" / "diabetes_risk_dataset.csv"
MODEL_PATH = Path(__file__).parent / "diabetes_model.joblib"

NUMERIC = ["age", "bmi", "glucose_level"]
BINARY = ["family_history", "smoker"]
CATEGORICAL = ["physical_activity_level"]
TARGET = "at_risk_diabetes"

# 1. Load data
df = pd.read_csv(DATA_PATH).dropna()
X = df[NUMERIC + BINARY + CATEGORICAL]
y = df[TARGET]
print(f"Loaded {len(df)} rows. Class balance:\n{y.value_counts(normalize=True).round(3)}\n")

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Simple pipeline: scale numbers, one-hot encode activity level, logistic regression
preprocess = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("bin", "passthrough", BINARY),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])
model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

# 4. Train
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred), "\n")
print(classification_report(y_test, y_pred, target_names=["Not at risk", "At risk"]))

# 6. Save
joblib.dump(model, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

# 7. Example prediction
example = pd.DataFrame([{
    "age": 55, "bmi": 31.0, "glucose_level": 140.0,
    "family_history": 1, "smoker": 0, "physical_activity_level": "low",
}])
proba = model.predict_proba(example)[0, 1]
print(f"\nExample patient -> risk probability: {proba:.2f} "
      f"({'At risk' if proba >= 0.5 else 'Not at risk'})")
