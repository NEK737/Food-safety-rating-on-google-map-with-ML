"""
ml_analysis.py
---------------
Machine Learning analysis for predictive food safety monitoring.
FAST_MODE = True → Quick runs (sample data, smaller models)
FAST_MODE = False → Full runs (entire dataset, bigger models)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    ConfusionMatrixDisplay
)
from sklearn.impute import SimpleImputer

# ------------------------
# Import project config
# ------------------------
sys.path.append(str(Path(__file__).resolve().parent.parent))  # Add CIS610 root
import config

sns.set_style(config.PLOT_STYLE)

# ==================================
# MODE: FAST vs FULL
# ==================================
FAST_MODE = True   # 👉 flip to False for full training

# ==================================
# LOAD DATASET
# ==================================
print(f"Loading dataset from {config.DATA_FILE}...")
df = pd.read_csv(config.DATA_FILE, low_memory=False)

# Keep only required columns
missing_cols = [c for c in config.MERGED_COLS if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing columns: {missing_cols}")
df = df[config.MERGED_COLS]

print(f"[OK] Loaded dataset with {df.shape[0]:,} rows and {df.shape[1]} columns")

# Sampling for FAST_MODE
if FAST_MODE:
    print("[FAST MODE] Using 5,000 rows sample for speed")
    df = df.sample(5000, random_state=42).reset_index(drop=True)
    n_trees = 50
    mlp_hidden = (64, 32)
else:
    print("[FULL MODE] Using entire dataset")
    n_trees = 300
    mlp_hidden = (128, 64)

# ==================================
# PREPROCESSING
# ==================================
df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
df = df[df["INSPECTION DATE"] >= "2015-01-01"].copy()

# Binary target: high risk = SCORE >= 28
df["Score_Bad"] = (df["SCORE"] >= 28).astype(int)

num_cols = ["SCORE", "TEMPERATURE_F", "HUMIDITY_PERCENT", "AIR_QUALITY_INDEX", "SURFACE_SCORE"]
cat_cols = ["BORO", "CUISINE DESCRIPTION", "GRADE", "RISK_FLAG"]

# OneHotEncoder compatibility
ohe_args = {"handle_unknown": "ignore", "min_frequency": 50}
if sklearn.__version__ >= "1.2":
    ohe_args["sparse_output"] = False
else:
    ohe_args["sparse"] = False

num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])
cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(**ohe_args))
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_cols),
    ("cat", cat_transformer, cat_cols)
])

# Train/test split
X = df[num_cols + cat_cols]
y = df["Score_Bad"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.10, random_state=config.SEED, stratify=y
)

# ==================================
# MODELS
# ==================================
results = []

# Random Forest
rf_clf = Pipeline([
    ("prep", preprocessor),
    ("rf", RandomForestClassifier(
        n_estimators=n_trees, random_state=config.SEED, n_jobs=-1))
])
rf_clf.fit(X_train, y_train)
rf_pred = rf_clf.predict(X_test)
results.append({
    "Model": "Random Forest",
    "Accuracy": accuracy_score(y_test, rf_pred),
    "Precision": precision_score(y_test, rf_pred),
    "Recall": recall_score(y_test, rf_pred),
    "F1": f1_score(y_test, rf_pred)
})

# SVM (skip in FAST_MODE because slow)
if not FAST_MODE:
    svm_clf = Pipeline([
        ("prep", preprocessor),
        ("svm", SVC(kernel="rbf", probability=True, random_state=config.SEED))
    ])
    svm_clf.fit(X_train, y_train)
    svm_pred = svm_clf.predict(X_test)
    results.append({
        "Model": "SVM RBF",
        "Accuracy": accuracy_score(y_test, svm_pred),
        "Precision": precision_score(y_test, svm_pred),
        "Recall": recall_score(y_test, svm_pred),
        "F1": f1_score(y_test, svm_pred)
    })

# MLP
mlp_clf = Pipeline([
    ("prep", preprocessor),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=mlp_hidden, max_iter=50 if FAST_MODE else 100,
        random_state=config.SEED))
])
mlp_clf.fit(X_train, y_train)
mlp_pred = mlp_clf.predict(X_test)
results.append({
    "Model": "MLP",
    "Accuracy": accuracy_score(y_test, mlp_pred),
    "Precision": precision_score(y_test, mlp_pred),
    "Recall": recall_score(y_test, mlp_pred),
    "F1": f1_score(y_test, mlp_pred)
})

# -------------------------------------------
# SAVE TRAINED MODELS
# -------------------------------------------
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Save Random Forest
joblib.dump(rf_clf, MODELS_DIR / "random_forest.pkl")
print("[OK] Random Forest model saved → models/random_forest.pkl")

# Save SVM
joblib.dump(svm_clf, MODELS_DIR / "svm_rbf.pkl")
print("[OK] SVM model saved → models/svm_rbf.pkl")

# Save MLP
joblib.dump(mlp_clf, MODELS_DIR / "mlp.pkl")
print("[OK] MLP model saved → models/mlp.pkl")
