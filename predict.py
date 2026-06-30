"""
predict.py — Task 01: Predict house price using the saved Linear Regression model.

Usage:
  python predict.py --sqft 2000 --bedrooms 3 --bathrooms 2
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

MODEL_PATH    = "saved_lr_model.pkl"
FEATURES_PATH = "lr_feature_names.pkl"


def load_assets(model_path=MODEL_PATH, features_path=FEATURES_PATH):
    """Load the saved regression model and feature names."""
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        print("  Run main.py first to train and save the model.")
        sys.exit(1)
    if not os.path.exists(features_path):
        print(f"[ERROR] Features file not found: {features_path}")
        sys.exit(1)
    model         = joblib.load(model_path)
    feature_names = joblib.load(features_path)
    print(f"[LOADED] Model         ← '{model_path}'")
    print(f"[LOADED] Feature names ← '{features_path}'")
    return model, feature_names


def predict(sqft, bedrooms, bathrooms,
            model_path=MODEL_PATH, features_path=FEATURES_PATH):
    """
    Predict house price for given features.

    Parameters
    ----------
    sqft      : float — square footage of living area
    bedrooms  : int   — number of bedrooms
    bathrooms : float — number of bathrooms

    Returns
    -------
    price : float — predicted house price in dollars
    """
    print("=" * 50)
    print("  Task 01 — House Price Prediction")
    print("=" * 50)

    model, feature_names = load_assets(model_path, features_path)

    # Build input dict; use model's training features
    # The saved model may have been trained on core or extended features.
    # We fill known values and default others to 0.
    input_dict = {
        "sqft_living":  sqft,
        "bedrooms":     bedrooms,
        "bathrooms":    bathrooms,
        # Extended feature defaults (median values for KC dataset)
        "floors":       1.5,
        "waterfront":   0,
        "view":         0,
        "condition":    3,
        "grade":        7,
        "sqft_above":   sqft * 0.8,
        "sqft_basement":sqft * 0.2,
        "yr_built":     1985,
        "lat":          47.5,
        "long":         -122.0,
        "sqft_living15":sqft,
    }

    row = pd.DataFrame(
        [[input_dict.get(f, 0) for f in feature_names]],
        columns=feature_names
    )
    price = model.predict(row)[0]
    price = max(0, price)  # prices can't be negative

    print(f"\n  Input:")
    print(f"    Square footage  : {sqft:,.0f} sqft")
    print(f"    Bedrooms        : {bedrooms}")
    print(f"    Bathrooms       : {bathrooms}")
    print(f"\n  Predicted Price : ${price:,.0f}  (~${price/1e6:.3f} M)")

    # Bar chart visualization
    fig, ax = plt.subplots(figsize=(5, 4))
    bar = ax.bar(["Predicted\nPrice"], [price / 1e6],
                 color="#4FC3F7", edgecolor="black", width=0.4)
    ax.set_ylabel("Price ($ millions)")
    ax.set_title("House Price Prediction", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(price / 1e6 * 1.3, 0.5))
    for rect in bar:
        ax.text(rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 0.01,
                f"${price:,.0f}",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig("custom_price_prediction.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("  Result saved as 'custom_price_prediction.png'")
    return price


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict house price using saved Linear Regression model."
    )
    parser.add_argument("--sqft",      type=float, required=True,
                        help="Square footage of living area (e.g. 2000).")
    parser.add_argument("--bedrooms",  type=int,   required=True,
                        help="Number of bedrooms (e.g. 3).")
    parser.add_argument("--bathrooms", type=float, required=True,
                        help="Number of bathrooms (e.g. 2).")
    parser.add_argument("--model",     type=str,   default=MODEL_PATH,
                        help="Path to saved model .pkl file.")
    parser.add_argument("--features",  type=str,   default=FEATURES_PATH,
                        help="Path to saved feature names .pkl file.")
    args = parser.parse_args()
    predict(args.sqft, args.bedrooms, args.bathrooms, args.model, args.features)
