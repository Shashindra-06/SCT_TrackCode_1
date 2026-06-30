"""
=============================================================
TASK 01 — Linear Regression: House Price Prediction
SkillCraft Technology Internship
=============================================================

PROBLEM STATEMENT:
------------------
Implement a linear regression model to predict the prices of
houses based on their square footage and the number of
bedrooms and bathrooms.

ALGORITHM CHOICE:
-----------------
Linear Regression is ideal here because:
  • The target variable (price) is continuous — regression task.
  • We expect an approximately linear relationship between
    features (sqft, bedrooms, bathrooms) and house price.
  • Linear models are highly interpretable — coefficients
    directly explain feature contributions to price.
  • Ridge and Lasso variants provide regularisation to handle
    multicollinearity and outliers.

DATASET:
--------
Kaggle "House Prices" dataset containing real estate listings
with features: square footage, bedrooms, bathrooms, floors,
waterfront, view, condition, grade, year built, etc.
We focus on: sqft_living, bedrooms, bathrooms as primary
features, then extend with more features for the improved model.

PREPROCESSING:
--------------
1. Load CSV data with pandas.
2. Handle missing values (fill or drop).
3. Remove outliers (IQR method on price).
4. Feature selection: sqft_living, bedrooms, bathrooms (core).
5. Standardise features with StandardScaler for Ridge/Lasso.
6. Train / test split: 80% / 20%, random_state=42.

EVALUATION METRICS:
-------------------
MAE, MSE, RMSE, R² Score (coefficient of determination).
"""

# =============================================================
# Import Libraries
# =============================================================
import os
import sys
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib

from tqdm import tqdm
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
np.random.seed(42)

print("=" * 60)
print("  TASK 01 — Linear Regression: House Price Prediction")
print("=" * 60)
print("All libraries imported successfully.\n")


# =============================================================
# Download Dataset
# =============================================================
def setup_kaggle():
    """
    Guide user through Kaggle API setup.
    In Google Colab, upload your kaggle.json via the file upload cell.
    """
    kaggle_dir  = os.path.join(os.path.expanduser("~"), ".kaggle")
    kaggle_json = os.path.join(kaggle_dir, "kaggle.json")

    if not os.path.exists(kaggle_json):
        print("[INFO] kaggle.json not found.")
        print("  Steps to set up Kaggle API:")
        print("  1. Go to https://www.kaggle.com/account")
        print("  2. Click 'Create New API Token' — downloads kaggle.json")
        print("  3a. Colab: run the upload cell below, then re-run this script.")
        print("  3b. Local: place kaggle.json in ~/.kaggle/  (Linux/Mac)")
        print("             or  C:\\Users\\<YourName>\\.kaggle\\  (Windows)")
        print()
        try:
            from google.colab import files
            print("  [Colab] Launching file upload dialog …")
            uploaded = files.upload()
            os.makedirs(kaggle_dir, exist_ok=True)
            for fn in uploaded:
                with open(kaggle_json, "w") as f:
                    f.write(uploaded[fn].decode())
            os.chmod(kaggle_json, 0o600)
            print("  [Colab] kaggle.json saved successfully.")
        except ImportError:
            print("  [Local] Please place kaggle.json in ~/.kaggle/ and re-run.")
            sys.exit(1)
    else:
        os.chmod(kaggle_json, 0o600)
        print("[INFO] kaggle.json found — Kaggle API ready.")


def download_dataset(data_dir="house_price_data"):
    """
    Download and extract the House Prices dataset from Kaggle.
    Dataset: harlfoxem/housesalesprediction
    Returns path to the CSV file.
    """
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "kc_house_data.csv")

    if os.path.exists(csv_path):
        print(f"[INFO] Dataset already available at '{csv_path}'.")
        return csv_path

    zip_path = os.path.join(data_dir, "housesalesprediction.zip")
    if not os.path.exists(zip_path):
        print("[INFO] Downloading dataset from Kaggle …")
        setup_kaggle()
        os.system(
            f"kaggle datasets download -d harlfoxem/housesalesprediction "
            f"-p {data_dir}"
        )

    if os.path.exists(zip_path):
        print("[INFO] Extracting dataset …")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    print(f"[INFO] Dataset ready at '{csv_path}'.")
    return csv_path


# =============================================================
# Load Dataset
# =============================================================
# Core features (as per task requirements)
CORE_FEATURES = ["sqft_living", "bedrooms", "bathrooms"]

# Extended features (for improved model)
EXTENDED_FEATURES = [
    "sqft_living", "bedrooms", "bathrooms",
    "floors", "waterfront", "view", "condition",
    "grade", "sqft_above", "sqft_basement",
    "yr_built", "lat", "long", "sqft_living15"
]

TARGET = "price"


def load_data(csv_path):
    """
    Load the house price CSV into a pandas DataFrame.

    Returns
    -------
    df : pd.DataFrame — raw dataset
    """
    df = pd.read_csv(csv_path)
    print(f"\n[INFO] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    print(f"  Columns : {list(df.columns)}")
    return df


# =============================================================
# Data Exploration
# =============================================================
def explore_data(df):
    """
    Exploratory data analysis: statistics, distributions, correlations.
    """
    print("\n" + "=" * 60)
    print("  DATA EXPLORATION")
    print("=" * 60)
    print(f"  Shape         : {df.shape}")
    print(f"  Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\n  Price Statistics:")
    print(f"    Min   : ${df[TARGET].min():>12,.0f}")
    print(f"    Max   : ${df[TARGET].max():>12,.0f}")
    print(f"    Mean  : ${df[TARGET].mean():>12,.0f}")
    print(f"    Median: ${df[TARGET].median():>12,.0f}")
    print(f"    Std   : ${df[TARGET].std():>12,.0f}")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("House Price — Exploratory Data Analysis", fontsize=15, fontweight="bold")

    # Price distribution
    axes[0, 0].hist(df[TARGET] / 1e6, bins=50, color="#4FC3F7", edgecolor="white")
    axes[0, 0].set_title("Price Distribution")
    axes[0, 0].set_xlabel("Price ($ millions)")
    axes[0, 0].set_ylabel("Count")

    # Price vs sqft_living
    axes[0, 1].scatter(df["sqft_living"], df[TARGET] / 1e6,
                       alpha=0.3, color="#81C784", s=10)
    axes[0, 1].set_title("Price vs. Sqft Living")
    axes[0, 1].set_xlabel("Square Footage (sqft)")
    axes[0, 1].set_ylabel("Price ($ millions)")

    # Price vs bedrooms
    bedroom_counts = sorted(df["bedrooms"].unique())
    bedroom_prices = [df[df["bedrooms"] == b][TARGET].median() / 1e6
                      for b in bedroom_counts]
    axes[0, 2].bar(bedroom_counts, bedroom_prices, color="#EF9A9A", edgecolor="black")
    axes[0, 2].set_title("Median Price vs. Bedrooms")
    axes[0, 2].set_xlabel("Number of Bedrooms")
    axes[0, 2].set_ylabel("Median Price ($ millions)")

    # Price vs bathrooms
    axes[1, 0].scatter(df["bathrooms"], df[TARGET] / 1e6,
                       alpha=0.4, color="#FFB74D", s=15)
    axes[1, 0].set_title("Price vs. Bathrooms")
    axes[1, 0].set_xlabel("Number of Bathrooms")
    axes[1, 0].set_ylabel("Price ($ millions)")

    # Correlation heatmap (core features)
    core_cols = CORE_FEATURES + [TARGET]
    corr = df[core_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=axes[1, 1], linewidths=0.5)
    axes[1, 1].set_title("Correlation Matrix (Core Features)")

    # sqft_living box plot by bedroom count
    bed_data = [df[df["bedrooms"] == b]["sqft_living"].values
                for b in [1, 2, 3, 4, 5] if len(df[df["bedrooms"] == b]) > 5]
    axes[1, 2].boxplot(bed_data, labels=[1, 2, 3, 4, 5][:len(bed_data)])
    axes[1, 2].set_title("Sqft Living by Bedroom Count")
    axes[1, 2].set_xlabel("Bedrooms")
    axes[1, 2].set_ylabel("Square Footage")

    plt.tight_layout()
    plt.savefig("task01_eda.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("\n[INFO] EDA plot saved as 'task01_eda.png'.")


# =============================================================
# Preprocessing
# =============================================================
def preprocess_data(df, features=CORE_FEATURES):
    """
    Clean and prepare the dataset for modelling.

    Steps:
    1. Drop rows with missing values in required columns.
    2. Remove extreme outliers (price > $4M) and invalid entries
       (bedrooms == 0, bathrooms == 0, sqft_living < 100).
    3. Select feature columns + target.
    4. Reset index.

    Parameters
    ----------
    df       : pd.DataFrame — raw dataset
    features : list of str  — feature column names

    Returns
    -------
    X : pd.DataFrame — feature matrix
    y : pd.Series    — target vector (price)
    """
    print("\n" + "=" * 60)
    print("  PREPROCESSING")
    print("=" * 60)
    print(f"  Raw samples: {len(df)}")

    # Drop rows with missing values in required columns
    cols_needed = features + [TARGET]
    df = df[cols_needed].dropna()
    print(f"  After dropna          : {len(df)}")

    # Remove extreme outliers
    df = df[df[TARGET] < 4_000_000]
    print(f"  After price cap (<$4M): {len(df)}")

    # Remove invalid entries
    if "bedrooms" in features:
        df = df[df["bedrooms"] > 0]
    if "bathrooms" in features:
        df = df[df["bathrooms"] > 0]
    if "sqft_living" in features:
        df = df[df["sqft_living"] >= 100]

    df = df.reset_index(drop=True)
    print(f"  Final clean samples   : {len(df)}")

    X = df[features]
    y = df[TARGET]
    print(f"  Features used: {features}")
    return X, y


# =============================================================
# Feature Engineering / Visualisation
# =============================================================
def plot_feature_distributions(X, y):
    """Plot the distribution of each feature and its scatter vs. price."""
    n = len(X.columns)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 8))
    fig.suptitle("Feature Distributions & Scatter vs. Price",
                 fontsize=14, fontweight="bold")

    for i, col in enumerate(X.columns):
        # Distribution
        axes[0, i].hist(X[col], bins=40, color="#7986CB", edgecolor="white")
        axes[0, i].set_title(f"{col} — Distribution")
        axes[0, i].set_xlabel(col)
        axes[0, i].set_ylabel("Count")

        # Scatter vs price
        axes[1, i].scatter(X[col], y / 1e6, alpha=0.3, s=8, color="#26C6DA")
        axes[1, i].set_title(f"{col} vs. Price")
        axes[1, i].set_xlabel(col)
        axes[1, i].set_ylabel("Price ($ millions)")

    plt.tight_layout()
    plt.savefig("task01_features.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("[INFO] Feature plot saved as 'task01_features.png'.")


# =============================================================
# Train / Test Split
# =============================================================
def split_data(X, y, test_size=0.2):
    """Split data into train/test sets (80/20 split, stratified by price bins)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    print(f"\n[INFO] Train size: {len(X_train):,}  |  Test size: {len(X_test):,}")
    return X_train, X_test, y_train, y_test


# =============================================================
# Model Building & Training
# =============================================================
def train_linear_regression(X_train, y_train):
    """Train a baseline Ordinary Least Squares (OLS) Linear Regression model."""
    print("\n[TRAINING] Ordinary Least Squares (Linear Regression) …")
    model = LinearRegression()
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    train_r2   = r2_score(y_train, train_pred)
    print(f"  Training R²: {train_r2:.4f}")
    return model


def train_ridge(X_train, y_train, alpha=1.0):
    """Train Ridge Regression (L2 regularisation) with feature scaling."""
    print(f"\n[TRAINING] Ridge Regression (alpha={alpha}) …")
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge",  Ridge(alpha=alpha, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    train_pred = pipe.predict(X_train)
    train_r2   = r2_score(y_train, train_pred)
    print(f"  Training R²: {train_r2:.4f}")
    return pipe


def train_lasso(X_train, y_train, alpha=100.0):
    """Train Lasso Regression (L1 regularisation) with feature scaling."""
    print(f"\n[TRAINING] Lasso Regression (alpha={alpha}) …")
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso",  Lasso(alpha=alpha, max_iter=10000, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    train_pred = pipe.predict(X_train)
    train_r2   = r2_score(y_train, train_pred)
    print(f"  Training R²: {train_r2:.4f}")
    return pipe


# =============================================================
# Evaluation
# =============================================================
def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate a regression model on the test set.

    Returns
    -------
    y_pred   : np.ndarray — predictions
    metrics  : dict        — MAE, MSE, RMSE, R²
    """
    print(f"\n{'='*60}")
    print(f"  EVALUATION — {model_name}")
    print(f"{'='*60}")
    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)

    print(f"  MAE  (Mean Abs Error)    : ${mae:>12,.0f}")
    print(f"  MSE  (Mean Sq  Error)    : ${mse:>12,.0f}")
    print(f"  RMSE (Root Mean Sq Err)  : ${rmse:>12,.0f}")
    print(f"  R²   (Variance Explained): {r2:.4f}  ({r2*100:.2f}%)")

    metrics = {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}
    return y_pred, metrics


def cross_validate_model(model, X, y, cv=5, model_name="Model"):
    """5-fold cross-validation for R² score."""
    print(f"\n[CV] {cv}-fold cross-validation — {model_name} …")
    scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
    print(f"  R² per fold : {[f'{s:.4f}' for s in scores]}")
    print(f"  Mean R²     : {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


# =============================================================
# Visualization
# =============================================================
def plot_predictions(y_test, y_pred_dict):
    """
    Scatter plot of Actual vs Predicted price for each model.
    A perfect model has all points on the diagonal.
    """
    n = len(y_pred_dict)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, y_pred_dict.items()):
        ax.scatter(y_test / 1e6, y_pred / 1e6,
                   alpha=0.3, s=10, color="#42A5F5")
        # Perfect prediction line
        lo = min(y_test.min(), y_pred.min()) / 1e6
        hi = max(y_test.max(), y_pred.max()) / 1e6
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=2, label="Perfect fit")
        ax.set_title(f"{name}\nActual vs. Predicted", fontsize=12)
        ax.set_xlabel("Actual Price ($ millions)")
        ax.set_ylabel("Predicted Price ($ millions)")
        ax.legend()

    plt.suptitle("Model Predictions: Actual vs. Predicted",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("task01_predictions.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("[INFO] Prediction scatter plot saved.")


def plot_residuals(y_test, y_pred_dict):
    """Residual plots — should show random scatter around 0 for a good model."""
    n = len(y_pred_dict)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, y_pred_dict.items()):
        residuals = y_test.values - y_pred
        ax.scatter(y_pred / 1e6, residuals / 1e3,
                   alpha=0.3, s=10, color="#EF5350")
        ax.axhline(0, color="black", linewidth=1.5, linestyle="--")
        ax.set_title(f"{name}\nResidual Plot", fontsize=12)
        ax.set_xlabel("Predicted Price ($ millions)")
        ax.set_ylabel("Residual ($ thousands)")

    plt.suptitle("Residual Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("task01_residuals.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("[INFO] Residual plot saved.")


def plot_residual_distribution(y_test, y_pred_dict):
    """Histogram of residuals — should approximate a normal distribution."""
    n = len(y_pred_dict)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, y_pred_dict.items()):
        residuals = (y_test.values - y_pred) / 1e3
        ax.hist(residuals, bins=60, color="#66BB6A", edgecolor="white")
        ax.axvline(0, color="red", linewidth=2, linestyle="--")
        ax.set_title(f"{name}\nResidual Distribution", fontsize=12)
        ax.set_xlabel("Residual ($ thousands)")
        ax.set_ylabel("Count")

    plt.suptitle("Residual Distributions",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("task01_residual_dist.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("[INFO] Residual distribution plot saved.")


def plot_feature_importance(model, feature_names, model_name="Linear Regression"):
    """
    Bar chart of feature coefficients (linear model).
    Larger absolute coefficient → stronger influence on price.
    """
    if hasattr(model, "named_steps"):
        # Pipeline: get inner estimator
        inner = model.named_steps.get("ridge") or model.named_steps.get("lasso")
        coeffs = inner.coef_
    else:
        coeffs = model.coef_

    fig, ax = plt.subplots(figsize=(max(8, len(feature_names) * 1.2), 5))
    colors = ["#EF9A9A" if c < 0 else "#90CAF9" for c in coeffs]
    ax.barh(feature_names, coeffs, color=colors, edgecolor="black")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title(f"{model_name} — Feature Coefficients",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Coefficient Value")
    plt.tight_layout()
    plt.savefig("task01_feature_importance.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("[INFO] Feature importance plot saved.")


def compare_models(metrics_dict):
    """Bar chart comparing MAE, RMSE, R² across models."""
    model_names = list(metrics_dict.keys())
    mae_vals  = [m["mae"]  / 1e3 for m in metrics_dict.values()]
    rmse_vals = [m["rmse"] / 1e3 for m in metrics_dict.values()]
    r2_vals   = [m["r2"]         for m in metrics_dict.values()]

    x = np.arange(len(model_names))
    w = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].bar(x, mae_vals,  color="#EF9A9A", edgecolor="black")
    axes[0].set_title("MAE ($ thousands)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=15, ha="right")

    axes[1].bar(x, rmse_vals, color="#FFCC80", edgecolor="black")
    axes[1].set_title("RMSE ($ thousands)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_names, rotation=15, ha="right")

    axes[2].bar(x, r2_vals,   color="#A5D6A7", edgecolor="black")
    axes[2].set_title("R² Score")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(model_names, rotation=15, ha="right")
    axes[2].set_ylim(0, 1)

    plt.suptitle("Model Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("task01_model_comparison.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("[INFO] Model comparison chart saved.")


# =============================================================
# Prediction on Custom Data
# =============================================================
def predict_custom(model, feature_names, values_dict):
    """
    Predict house price given a custom set of feature values.

    Parameters
    ----------
    model         : trained model (or pipeline)
    feature_names : list of str — feature names in training order
    values_dict   : dict — {feature_name: value}

    Returns
    -------
    price : float — predicted house price in dollars
    """
    row = pd.DataFrame([[values_dict.get(f, 0) for f in feature_names]],
                       columns=feature_names)
    price = model.predict(row)[0]
    print(f"\n  Input features : {values_dict}")
    print(f"  Predicted price: ${price:,.0f}")
    return price


# =============================================================
# Save / Load Model
# =============================================================
def save_model(model, feature_names,
               model_path="saved_lr_model.pkl",
               features_path="lr_feature_names.pkl"):
    """Save trained model and feature names using joblib."""
    joblib.dump(model,         model_path)
    joblib.dump(feature_names, features_path)
    print(f"\n[SAVED] Model         → '{model_path}'")
    print(f"[SAVED] Feature names → '{features_path}'")


def load_model(model_path="saved_lr_model.pkl",
               features_path="lr_feature_names.pkl"):
    """Load saved model and feature names."""
    model         = joblib.load(model_path)
    feature_names = joblib.load(features_path)
    print(f"[LOADED] Model         ← '{model_path}'")
    print(f"[LOADED] Feature names ← '{features_path}'")
    return model, feature_names


# =============================================================
# MAIN PIPELINE
# =============================================================
if __name__ == "__main__":

    # ---- Download & Load ----
    csv_path = download_dataset("house_price_data")
    df = load_data(csv_path)

    # ---- Exploration ----
    explore_data(df)

    # ---- Preprocessing (Core Features: sqft, bedrooms, bathrooms) ----
    X_core, y = preprocess_data(df, features=CORE_FEATURES)
    plot_feature_distributions(X_core, y)

    # ---- Train/Test Split ----
    X_train, X_test, y_train, y_test = split_data(X_core, y, test_size=0.2)

    # ---- Train Models ----
    lr_model    = train_linear_regression(X_train, y_train)
    ridge_model = train_ridge(X_train, y_train, alpha=1.0)
    lasso_model = train_lasso(X_train, y_train, alpha=100.0)

    # ---- Evaluate ----
    y_pred_lr,    metrics_lr    = evaluate_model(lr_model,    X_test, y_test, "Linear Regression")
    y_pred_ridge, metrics_ridge = evaluate_model(ridge_model, X_test, y_test, "Ridge Regression")
    y_pred_lasso, metrics_lasso = evaluate_model(lasso_model, X_test, y_test, "Lasso Regression")

    # ---- Cross-Validation ----
    cross_validate_model(lr_model,    X_core, y, cv=5, model_name="Linear Regression")
    cross_validate_model(ridge_model, X_core, y, cv=5, model_name="Ridge Regression")

    # ---- Visualizations ----
    y_pred_dict = {
        "Linear Regression": y_pred_lr,
        "Ridge Regression":  y_pred_ridge,
        "Lasso Regression":  y_pred_lasso,
    }
    plot_predictions(y_test, y_pred_dict)
    plot_residuals(y_test, y_pred_dict)
    plot_residual_distribution(y_test, y_pred_dict)
    plot_feature_importance(lr_model, CORE_FEATURES, "Linear Regression")

    metrics_dict = {
        "Linear Regression": metrics_lr,
        "Ridge Regression":  metrics_ridge,
        "Lasso Regression":  metrics_lasso,
    }
    compare_models(metrics_dict)

    # ---- Improved Model: Extended Features ----
    print("\n" + "=" * 60)
    print("  IMPROVED MODEL — Extended Features")
    print("=" * 60)
    available_ext = [c for c in EXTENDED_FEATURES if c in df.columns]
    X_ext, y_ext = preprocess_data(df, features=available_ext)
    X_tr_e, X_te_e, y_tr_e, y_te_e = split_data(X_ext, y_ext, test_size=0.2)

    lr_ext    = train_linear_regression(X_tr_e, y_tr_e)
    ridge_ext = train_ridge(X_tr_e, y_tr_e, alpha=1.0)

    y_pred_lr_ext,    metrics_lr_ext    = evaluate_model(lr_ext,    X_te_e, y_te_e, "LR (Extended)")
    y_pred_ridge_ext, metrics_ridge_ext = evaluate_model(ridge_ext, X_te_e, y_te_e, "Ridge (Extended)")

    plot_feature_importance(ridge_ext, available_ext, "Ridge (Extended Features)")

    # Summary
    print("\n" + "=" * 60)
    print("  SUMMARY — All Models")
    print("=" * 60)
    all_metrics = {
        "LR (Core)":          metrics_lr,
        "Ridge (Core)":       metrics_ridge,
        "Lasso (Core)":       metrics_lasso,
        "LR (Extended)":      metrics_lr_ext,
        "Ridge (Extended)":   metrics_ridge_ext,
    }
    for name, m in all_metrics.items():
        print(f"  {name:<22} | MAE ${m['mae']/1e3:>6.1f}K | "
              f"RMSE ${m['rmse']/1e3:>6.1f}K | R² {m['r2']:.4f}")

    # ---- Save Best Model (Ridge with Extended Features) ----
    save_model(ridge_ext, available_ext)

    # ---- Reload & Verify ----
    loaded_model, loaded_features = load_model()
    y_loaded = loaded_model.predict(X_te_e)
    r2_loaded = r2_score(y_te_e, y_loaded)
    print(f"\n[VERIFY] Loaded model R²: {r2_loaded:.4f}")

    # ---- Custom Prediction Demo ----
    sample_house = {
        "sqft_living": 2000,
        "bedrooms":    3,
        "bathrooms":   2,
    }
    print("\n[DEMO] Predicting price for a custom house …")
    predict_custom(lr_model, CORE_FEATURES, sample_house)

    print("\n" + "=" * 60)
    print("  Task 01 complete! All outputs saved.")
    print("=" * 60)
