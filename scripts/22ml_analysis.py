"""
ml_analysis.py
----------------
Machine Learning analysis for predictive food safety monitoring.
Uses shared configuration from config.py.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ML / preprocessing imports
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score
from sklearn.impute import SimpleImputer
from pathlib import Path
import matplotlib.pyplot as plt



# ------------------------
# Import project config
# ------------------------
sys.path.append(str(Path(__file__).resolve().parent.parent))  # Add CIS610 root
import config

sns.set_style(config.PLOT_STYLE)

FAST_MODE = True  # 👉 Set to False for full training
# ==================================
# Load dataset
# ==================================
print(f"Loading dataset from {config.DATA_FILE}...")

# Step 1: Load full dataset (don’t subset here)
df = pd.read_csv(config.DATA_FILE, low_memory=False)

# Step 2: Restrict to the columns defined in config.py
# (MERGED_COLS should include both inspection + IoT features)
missing_cols = [c for c in config.MERGED_COLS if c not in df.columns]
if missing_cols:
    raise ValueError(f"These columns are missing from dataset: {missing_cols}")

df = df[config.MERGED_COLS]

print(f"[OK] Loaded dataset with {df.shape[0]:,} rows and {df.shape[1]} columns")


# Basic filtering
#df = df.dropna(subset=["SCORE", "INSPECTION DATE"])
df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
df = df[df["INSPECTION DATE"] >= "2015-01-01"].copy()

# Binary target: bad score if >=28
df["Score_Bad"] = (df["SCORE"] >= 28).astype(int)

# Candidate features
num_cols = ["Temperature_F", "Humidity_percent", "Air_Quality_Index", "Surface_Score", "SCORE"]
cat_cols = ["GRADE", "BORO", "CUISINE DESCRIPTION", "VIOLATION CODE"]

# =========================
# PREPROCESSING PIPELINE
# =========================
# Handle version compatibility for OneHotEncoder
ohe_args = {
    "handle_unknown": "ignore",
    "min_frequency": 50
}
if sklearn.__version__ >= "1.2":
    ohe_args["sparse_output"] = False   # for sklearn >=1.2 (your case: 1.7)
else:
    ohe_args["sparse"] = False          # for sklearn <1.2

# Define numeric and categorical columns
num_cols = ["SCORE", "TEMPERATURE_F", "HUMIDITY_PERCENT",
            "AIR_QUALITY_INDEX", "SURFACE_SCORE"]
cat_cols = ["BORO", "CUISINE DESCRIPTION", "GRADE", "RISK_FLAG"]

# Numeric pipeline: impute missing values, then scale
num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

# Categorical pipeline: impute missing, then one-hot encode
cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(**ohe_args))
])

# Combine them into a ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols)
    ]
)




# Train/test split
X = df[num_cols + cat_cols]
y = df["Score_Bad"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=config.SEED, stratify=y)

# ------------------------
# Models
# ------------------------

results = []


# Random Forest (faster)
rf_clf = Pipeline(steps=[("prep", preprocessor),
                         ("rf", RandomForestClassifier(random_state=config.SEED, n_estimators=50))])
rf_clf.fit(X_train, y_train)
rf_pred = rf_clf.predict(X_test)
results.append({
    "Model": "Random Forest",
    "Accuracy": accuracy_score(y_test, rf_pred),
    "Precision": precision_score(y_test, rf_pred),
    "Recall": recall_score(y_test, rf_pred),
    "F1": f1_score(y_test, rf_pred)
})

# SVM
svm_clf = Pipeline(steps=[("prep", preprocessor),
                          ("scale", StandardScaler(with_mean=False)),
                          ("svm", SVC(kernel="rbf", probability=True, random_state=config.SEED))])
svm_clf.fit(X_train, y_train)
svm_pred = svm_clf.predict(X_test)
results.append({
    "Model": "SVM RBF",
    "Accuracy": accuracy_score(y_test, svm_pred),
    "Precision": precision_score(y_test, svm_pred),
    "Recall": recall_score(y_test, svm_pred),
    "F1": f1_score(y_test, svm_pred)
})

# MLP (faster)
mlp_clf = Pipeline(steps=[("prep", preprocessor),
                          ("scale", StandardScaler(with_mean=False)),
                          ("mlp", MLPClassifier(hidden_layer_sizes=(128,64), max_iter=30, random_state=config.SEED))])
mlp_clf.fit(X_train, y_train)
mlp_pred = mlp_clf.predict(X_test)
results.append({
    "Model": "MLP",
    "Accuracy": accuracy_score(y_test, mlp_pred),
    "Precision": precision_score(y_test, mlp_pred),
    "Recall": recall_score(y_test, mlp_pred),
    "F1": f1_score(y_test, mlp_pred)
})

# Make sure logs/ exists
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Save results DataFrame
results_df = pd.DataFrame(results)
print(results_df)

out_path = LOGS_DIR / "ml_results.csv"
results_df.to_csv(out_path, index=False)
print(f"[OK] Results saved to {out_path}")

# Confusion Matrix (Random Forest example)
plots_dir = Path("plots/ml")
plots_dir.mkdir(parents=True, exist_ok=True)

disp = ConfusionMatrixDisplay.from_estimator(rf_clf, X_test, y_test)
plt.title("Confusion Matrix - Random Forest")
plt.savefig(plots_dir / "cm_rf.png")
plt.close()
print(f"[OK] Confusion matrix saved to {plots_dir / 'cm_rf.png'}")

# -------------------------------------------
# SAVE TRAINED MODELS
# -------------------------------------------

# Make sure models directory exists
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





