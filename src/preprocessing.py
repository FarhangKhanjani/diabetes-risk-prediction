"""Data loading and cleaning for the Pima diabetes dataset.

Order of the cleaning steps matters:

1. Zeros that are medically impossible (e.g. glucose = 0) are marked missing.
2. Missing values are filled with the training-set median.
3. Outliers are clipped to IQR limits learned from the training set.
4. (Optional, off by default) interaction features are added. Tested with
   5-fold CV on the training set: logistic regression without them scored
   AUC 0.849 vs 0.844 with them, so the final model does not use them.

Marking zeros as missing must happen before clipping. Otherwise clipping
raises a zero to the lower limit (e.g. glucose 0 -> 41.5), and it is no
longer recognised as missing.

Every step that learns something from data (medians, clip limits, scaling)
is inside a scikit-learn Pipeline, so it is fitted on training data only,
including inside each cross-validation fold.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
TARGET = "Outcome"
DATA_PATH = Path(__file__).resolve().parent.parent / "Data" / "diabetes.csv"

# Columns where a value of 0 is impossible and means "not measured".
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_data(path=DATA_PATH):
    """Return features X and target y."""
    df = pd.read_csv(path)
    return df.drop(columns=[TARGET]), df[TARGET]


def split_data(X, y, test_size=0.2):
    """Stratified train/test split, so both sets have the same share of diabetic patients."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def zeros_to_nan(X):
    """Replace impossible zeros with NaN so they are treated as missing."""
    X = X.copy()
    X[ZERO_MEANS_MISSING] = X[ZERO_MEANS_MISSING].replace(0, np.nan)
    return X


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip each column to [Q1 - k*IQR, Q3 + k*IQR], with limits learned in fit()."""

    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = q1 - self.k * iqr
        self.upper_ = q3 + self.k * iqr
        return self

    def transform(self, X):
        return pd.DataFrame(X).clip(lower=self.lower_, upper=self.upper_, axis=1)


def add_features(X):
    """Add interaction and flag features."""
    X = X.copy()
    X["Glucose_BMI"] = X["Glucose"] * X["BMI"]
    X["Age_Glucose"] = X["Age"] * X["Glucose"]
    X["BMI_Age"] = X["BMI"] * X["Age"]
    X["High_Glucose"] = (X["Glucose"] > 140).astype(int)
    X["Obese"] = (X["BMI"] > 30).astype(int)
    return X


def build_preprocessor(scale=False, engineered_features=False):
    """Cleaning steps as one Pipeline.

    scale=True for logistic regression. engineered_features=True adds the
    interaction features (kept only to reproduce the comparison).
    """
    steps = [
        ("zeros_to_nan", FunctionTransformer(zeros_to_nan)),
        ("impute_median", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("clip_outliers", IQRClipper()),
    ]
    if engineered_features:
        steps.append(("add_features", FunctionTransformer(add_features)))
    if scale:
        steps.append(("scale", StandardScaler().set_output(transform="pandas")))
    return Pipeline(steps)
