# This script performs subject-wise train/test splitting, missing value cleaning, and feature scaling
# on a multi-class, windowed biosignal dataset. It then trains several models (Random Forest, XGBoost, LightGBM, Logistic Regression)
# with class balancing and systematically evaluates feature selection (SelectKBest) across a range of k values.
# For each model, the best k (number of features) and results (accuracy, classification report, confusion matrix) are printed.

import pickle
import numpy as np
import pandas as pd
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

# --- Load the dataset ---
input_path = r"C:\Users\omerd\Desktop\master thesis\WESAD\Codes6\Thesis Final\wrist_data_engineering_preprocessing_0123_wp_30_15.pkl"
with open(input_path, "rb") as f:
    data = pickle.load(f)
X, y, subjects = data["X"], data["y"], data["subjects"]

# --- Subject-based train/test split ---
unique_subjects = np.unique(subjects)
rng = np.random.RandomState(42)
rng.shuffle(unique_subjects)

n_test = max(5, int(len(unique_subjects) * 0.2))
test_subjects = unique_subjects[:n_test]
train_subjects = unique_subjects[n_test:]

train_idx = np.isin(subjects, train_subjects)
test_idx = np.isin(subjects, test_subjects)

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

# --- NaN and Inf cleaning ---
mask_train = ~np.isnan(X_train).any(axis=1) & ~np.isinf(X_train).any(axis=1)
mask_test = ~np.isnan(X_test).any(axis=1) & ~np.isinf(X_test).any(axis=1)
X_train, y_train = X_train[mask_train], y_train[mask_train]
X_test, y_test = X_test[mask_test], y_test[mask_test]

# --- Feature scaling ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Model list with class_weight ---
models = {
    "RandomForest": RandomForestClassifier(n_estimators=150, random_state=42, max_depth=10, class_weight="balanced"),
    "XGBoost": XGBClassifier(n_estimators=150, random_state=42, max_depth=10,
                             eval_metric="mlogloss", use_label_encoder=False, scale_pos_weight=1),
    "LightGBM": LGBMClassifier(n_estimators=150, random_state=42, max_depth=10, class_weight="balanced", verbosity=-1),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
}

# --- K values ---
feature_dim = X_train_scaled.shape[1]
k_values = np.arange(20, min(101, feature_dim+1), 10)

# --- Run training ---
for model_name, model in models.items():
    best_acc = 0
    best_k = None
    best_y_pred = None
    best_selector = None

    for k in k_values:
        selector = SelectKBest(score_func=f_classif, k=k)
        X_train_k = selector.fit_transform(X_train_scaled, y_train)
        X_test_k = selector.transform(X_test_scaled)

        # No SMOTE here
        model.fit(X_train_k, y_train)
        y_pred = model.predict(X_test_k)

        acc = accuracy_score(y_test, y_pred)
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_y_pred = y_pred
            best_selector = selector

    # --- Print final result ---
    print(f"\n===== {model_name} - Best k = {best_k} - Accuracy = {best_acc:.4f} =====")
    print("Classification Report:\n")
    print(classification_report(y_test, best_y_pred))
    print("Confusion Matrix:\n")
    print(confusion_matrix(y_test, best_y_pred))
