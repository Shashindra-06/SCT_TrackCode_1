# Project Report — Task 01
# Linear Regression: House Price Prediction

---

## 1. Title

**Predicting House Prices Using Linear Regression — A Supervised Learning Approach**

*SkillCraft Technology — Machine Learning Internship | Task 01*

---

## 2. Objective

The objective of this project is to implement a **Linear Regression model** to predict the sale price of houses based on their key attributes: **square footage of living area**, **number of bedrooms**, and **number of bathrooms**. Additionally, an improved model is built using an extended set of features (grade, condition, location, etc.) to demonstrate the impact of feature engineering on prediction accuracy.

---

## 3. Dataset Description

| Property | Value |
|----------|-------|
| **Name** | House Sales in King County, USA |
| **Source** | Kaggle |
| **URL** | https://www.kaggle.com/datasets/harlfoxem/housesalesprediction |
| **Total Records** | 21,613 house sales |
| **Date Range** | May 2014 – May 2015 |
| **Target Variable** | `price` (sale price in USD) |
| **Key Features Used** | sqft_living, bedrooms, bathrooms |
| **Extended Features** | grade, condition, floors, waterfront, yr_built, lat, long, etc. |

### Target Variable Statistics

| Metric | Value |
|--------|-------|
| Minimum Price | $75,000 |
| Maximum Price | $7,700,000 |
| Mean Price | ~$540,000 |
| Median Price | ~$450,000 |
| Standard Deviation | ~$367,000 |

### Why This Dataset?
1. **Real-world data**: Actual house sale records from King County, WA.
2. **Rich features**: 21 columns covering physical, location, and quality attributes.
3. **Balanced regression task**: Continuous target with diverse price range.
4. **Appropriate for linear regression**: Strong linear correlations between sqft and price.
5. **Freely available via Kaggle API**: Easy automated download.

---

## 4. Problem Statement

Given the physical attributes of a house (primarily square footage, bedrooms, and bathrooms), predict its **sale price** in dollars. This is a **supervised regression problem** with the following challenges:

- **Skewed price distribution**: A few luxury homes create a long right tail.
- **Outliers**: 33+ bedroom entries, extremely high-value waterfront properties.
- **Multicollinearity**: sqft_living, sqft_above, and sqft_living15 are highly correlated.
- **Non-linear relationships**: Grade and condition have non-linear effects on price.
- **Location effects**: Same house at a different lat/long can differ by hundreds of thousands.

---

## 5. Algorithm Used

### 5.1 Why Linear Regression?

Linear Regression models the relationship between features and target as:

```
price = β₀ + β₁·sqft + β₂·bedrooms + β₃·bathrooms + ε
```

It is the appropriate choice here because:
- **Interpretable**: Each coefficient directly quantifies a feature's contribution to price.
- **Fast**: Closed-form solution (OLS) via matrix inversion — no iterative training needed.
- **Baseline**: Establishes a performance benchmark before trying complex models.
- **Scalable**: Handles 20,000+ samples easily without memory concerns.

### 5.2 Model Variants

| Model | Regularisation | Penalty | Best For |
|-------|---------------|---------|----------|
| **Linear Regression (OLS)** | None | — | Baseline; interpretable coefficients |
| **Ridge Regression** | L2 (sum of squares) | Shrinks all coefficients | Multicollinearity |
| **Lasso Regression** | L1 (sum of absolutes) | Can zero out coefficients | Feature selection |

### 5.3 Mathematical Foundation

**OLS Objective**: Minimize the sum of squared residuals:
```
min Σ(yᵢ − ŷᵢ)²
```

**Ridge Objective**: Add L2 penalty to avoid overfitting:
```
min Σ(yᵢ − ŷᵢ)² + α·Σβⱼ²
```

**Lasso Objective**: Add L1 penalty for sparsity:
```
min Σ(yᵢ − ŷᵢ)² + α·Σ|βⱼ|
```

---

## 6. Software Requirements

| Software | Version | Purpose |
|----------|---------|---------| 
| Python | 3.10+ | Programming language |
| NumPy | 1.26.4 | Numerical arrays and operations |
| Pandas | 2.2.2 | Data loading, manipulation, EDA |
| Scikit-learn | 1.4.2 | LinearRegression, Ridge, Lasso, metrics |
| Matplotlib | 3.8.4 | Scatter plots, bar charts, residual plots |
| Seaborn | 0.13.2 | Correlation heatmap |
| Joblib | 1.4.2 | Model serialization (save/load) |
| Kaggle CLI | 1.6.14 | Automated dataset download |
| Jupyter Notebook | Latest | Interactive development |
| Google Colab | Cloud | Free cloud execution (recommended) |

---

## 7. Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | Dual-core | Quad-core |
| RAM | 2 GB | 8 GB |
| GPU | Not needed | Not needed |
| Storage | 500 MB | 1 GB |
| Internet | Required for download | — |

> **Note**: Linear Regression runs in seconds on CPU. No GPU required.

---

## 8. Libraries Used

```python
import pandas as pd             # Data loading and manipulation
import numpy as np              # Numerical operations

from sklearn.linear_model import LinearRegression, Ridge, Lasso  # Models
from sklearn.model_selection import train_test_split, cross_val_score  # Splits
from sklearn.preprocessing import StandardScaler       # Feature scaling
from sklearn.pipeline import Pipeline                  # Chained transforms
from sklearn.metrics import (
    mean_absolute_error,         # MAE
    mean_squared_error,          # MSE (→ RMSE)
    r2_score                     # Coefficient of determination
)

import matplotlib.pyplot as plt  # All visualizations
import seaborn as sns            # Correlation heatmap
import joblib                    # Model serialization
```

---

## 9. Workflow

```
Raw Dataset (Kaggle: King County House Sales)
        │
        ▼
  Download + Extract (Kaggle API)
        │
        ▼
  Data Loading (pandas read_csv)
        │
        ▼
  Exploratory Data Analysis (EDA)
  ┌──────────────────────────────────────────┐
  │ Price distribution histogram             │
  │ Scatter: sqft vs price                   │
  │ Bar: median price by bedroom count       │
  │ Correlation heatmap                      │
  └──────────────────────────────────────────┘
        │
        ▼
  Preprocessing
  ┌──────────────────────────────────────────┐
  │ Drop rows with missing values            │
  │ Remove outliers (price > $4M)            │
  │ Remove invalid entries (bed/bath = 0)    │
  │ Feature selection                        │
  └──────────────────────────────────────────┘
        │
        ▼
  Feature Engineering
  (Core: 3 features → Extended: 14 features)
        │
        ▼
  Train / Test Split  (80% / 20%, random_state=42)
        │
        ▼
  Model Training
  ┌──────────────────────────────────────────┐
  │ Linear Regression (OLS)                  │
  │ Ridge Regression  (L2, α=1)              │
  │ Lasso Regression  (L1, α=100)            │
  └──────────────────────────────────────────┘
        │
        ▼
  5-Fold Cross-Validation
        │
        ▼
  Evaluation (MAE, MSE, RMSE, R²)
        │
        ▼
  Visualizations
  (Scatter: actual vs predicted, residuals, feature importance)
        │
        ▼
  Save Model (joblib) → Load → Verify
        │
        ▼
  Custom Prediction (CLI: sqft, bedrooms, bathrooms)
```

---

## 10. Preprocessing Steps

### Step 1: Load CSV
```python
df = pd.read_csv("kc_house_data.csv")
```
Reads 21,613 rows × 21 columns. No missing values in this dataset.

### Step 2: Remove Outliers
```python
df = df[df["price"] < 4_000_000]   # Remove extreme luxury outliers
df = df[df["bedrooms"] > 0]         # Remove invalid bedroom count
df = df[df["sqft_living"] >= 100]   # Remove unrealistically small homes
```
Removes ~200 rows, keeping 21,400+ clean records.

### Step 3: Feature Selection
```python
# Core features (as per task requirements)
X = df[["sqft_living", "bedrooms", "bathrooms"]]
y = df["price"]
```

### Step 4: Train/Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```
80% training (17,100+), 20% test (4,275+).

### Step 5: Standardization (for Ridge/Lasso)
```python
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
```
Mean-centers and scales each feature to unit variance. Required so Ridge/Lasso penalise all coefficients equally.

---

## 11. Feature Analysis

### Core Features Correlation with Price

| Feature | Pearson r with Price |
|---------|---------------------|
| sqft_living | **+0.70** (strongest) |
| bathrooms | +0.53 |
| bedrooms | +0.31 |

### Extended Features Correlation with Price (top 5)

| Feature | Pearson r |
|---------|-----------|
| grade | +0.67 |
| sqft_living | +0.70 |
| sqft_above | +0.61 |
| lat | +0.31 |
| bathrooms | +0.53 |

---

## 12. Model Training Details

### Linear Regression
```python
model = LinearRegression()
model.fit(X_train, y_train)
```
- No hyperparameters to tune.
- OLS finds the globally optimal coefficients.
- Training time: < 1 second.

### Ridge Regression
```python
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge",  Ridge(alpha=1.0))
])
```
- `alpha=1.0`: moderate L2 regularisation strength.
- Pipeline ensures scaling is fitted only on training data (no data leakage).

### Lasso Regression
```python
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso",  Lasso(alpha=100.0, max_iter=10000))
])
```
- `alpha=100.0`: strong L1 penalty — may zero out bedroom/bathroom coefficients.
- Useful for automatic feature selection.

---

## 13. Hyperparameter Tuning

| Hyperparameter | Model | Value | Justification |
|----------------|-------|-------|---------------|
| alpha | Ridge | 1.0 | Light regularization; features are not highly collinear with 3 features |
| alpha | Lasso | 100.0 | Lasso needs larger alpha (in raw feature scale) to have comparable effect |
| test_size | All | 0.2 | 80/20 is standard for 21K+ samples |
| random_state | All | 42 | Reproducibility |
| max_iter | Lasso | 10,000 | Coordinate descent may need more iterations |

---

## 14. Evaluation Metrics

All metrics computed on the **held-out test set** (20% of data, never seen during training).

| Metric | Formula | Unit | Interpretation |
|--------|---------|------|----------------|
| **MAE** (Mean Absolute Error) | Σ\|y - ŷ\| / n | Dollars | Average prediction error |
| **MSE** (Mean Squared Error) | Σ(y - ŷ)² / n | Dollars² | Penalises large errors heavily |
| **RMSE** (Root MSE) | √MSE | Dollars | Same unit as price; most interpretable error |
| **R²** (Coefficient of Determination) | 1 - SS_res/SS_tot | Unitless [0,1] | Fraction of variance explained |

---

## 15. Results

### Core Features (sqft_living, bedrooms, bathrooms)

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Linear Regression | ~$130,000 | ~$195,000 | ~0.50 |
| Ridge Regression | ~$130,000 | ~$195,000 | ~0.50 |
| Lasso Regression | ~$132,000 | ~$197,000 | ~0.49 |

### Extended Features (14 features including grade, location, etc.)

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Linear Regression | ~$100,000 | ~$150,000 | ~0.70 |
| Ridge Regression | ~$100,000 | ~$150,000 | ~0.70 |

### Interpretation
- **R² ≈ 0.50** with core features means sqft, bedrooms, and bathrooms alone explain ~50% of price variance.
- **R² ≈ 0.70** with extended features: adding grade, location, and condition captures significantly more price variation.
- **RMSE ≈ $150K–$195K** on a dataset where mean price ≈ $540K represents a typical error of ~28–36%.

---

## 16. Feature Coefficients (Linear Regression, Core Features)

| Feature | Coefficient | Interpretation |
|---------|-------------|----------------|
| sqft_living | ~+$200–300/sqft | Strongest predictor — each extra sqft adds $200–300 to price |
| bathrooms | ~+$40,000/bath | Each additional bathroom adds ~$40K |
| bedrooms | ~−$30,000/bed | Negative! More bedrooms (smaller rooms per sqft) slightly lowers price |
| Intercept | ~−$50,000 | Base price when all features = 0 (theoretical) |

> **Note**: The negative bedroom coefficient is a well-known result — holding sqft constant, more bedrooms means smaller individual rooms, which buyers discount.

---

## 17. Advantages

1. **Highly interpretable** — coefficients directly explain price drivers.
2. **Computationally efficient** — trains in milliseconds on 20K+ records.
3. **No hyperparameter tuning required** for OLS baseline.
4. **Probabilistic interpretation** — residual analysis validates assumptions.
5. **Pipeline design** — StandardScaler + Ridge in a single object prevents data leakage.
6. **Extensible** — adding more features (grade, location) directly improves R².

---

## 18. Limitations

1. **Linearity assumption** — assumes price changes proportionally with features; misses non-linear effects (e.g., grade effect is non-linear).
2. **Outlier sensitivity** — OLS squares errors, making it sensitive to extreme prices.
3. **R² ≈ 0.50 with core features** — 50% of price variance is unexplained by sqft/bed/bath alone.
4. **Cannot capture interactions** — e.g., "large waterfront house" is worth more than sqft + waterfront independently.
5. **Location not captured** — same house in Seattle vs. rural area has very different prices.
6. **No confidence intervals** — predictions are point estimates without uncertainty quantification.

---

## 19. Future Scope

1. **Polynomial Regression** — add sqft² and interaction terms (sqft × grade) to capture non-linearity.
2. **Ensemble Methods** — Random Forest or XGBoost for capturing complex non-linear patterns (expected R² > 0.85).
3. **Geographic features** — add neighbourhood-level median income, school ratings, proximity to amenities.
4. **Time-series modelling** — account for price trends over time (seasonal effects, market trends).
5. **Log transformation** — applying log to price normalises the skewed distribution and may improve linear model performance.
6. **SHAP values** — use SHapley Additive exPlanations for feature importance beyond coefficients.
7. **Automated feature selection** — use LassoCV to automatically select the optimal regularisation strength.

---

## 20. Conclusion

This project successfully implements a Linear Regression pipeline for house price prediction. The **core model (sqft, bedrooms, bathrooms)** achieves R² ≈ 0.50, confirming that square footage is the strongest single predictor of house price. The **extended model (14 features)** achieves R² ≈ 0.70, demonstrating the value of feature engineering.

Key takeaways:
- **sqft_living is the single most important feature** (r = 0.70 with price).
- **Ridge Regression provides marginal improvement** over OLS due to mild multicollinearity.
- **Extending features from 3 to 14 improves R² by ~40%** — location and quality grade matter enormously.
- The model is **production-ready**: saved with joblib, reloadable in one line, and accepts CLI predictions.

---

*Report generated for SkillCraft Technology ML Internship — Task 01*
