import numpy as np
import pandas as pd

from src.preprocessing import build_preprocessor


def make_train():
    """Small training set: one patient has glucose 0 (not measured)."""
    rng = np.random.default_rng(0)
    n = 40
    return pd.DataFrame({
        "Pregnancies": rng.integers(0, 10, n),
        "Glucose": np.r_[0, rng.integers(90, 160, n - 1)],
        "BloodPressure": rng.integers(60, 90, n),
        "SkinThickness": rng.integers(15, 40, n),
        "Insulin": rng.integers(50, 200, n),
        "BMI": rng.uniform(22, 40, n).round(1),
        "DiabetesPedigreeFunction": rng.uniform(0.1, 1.5, n).round(3),
        "Age": rng.integers(21, 70, n),
    })


def test_zero_glucose_becomes_training_median_not_clip_floor():
    X = make_train()
    pipe = build_preprocessor().fit(X)
    out = pipe.transform(X)

    median_of_measured = X.loc[X["Glucose"] > 0, "Glucose"].median()
    clip_floor = pipe.named_steps["clip_outliers"].lower_["Glucose"]

    assert out.loc[0, "Glucose"] == median_of_measured
    assert out.loc[0, "Glucose"] != clip_floor


def test_no_missing_values_after_preprocessing():
    X = make_train()
    X.loc[1, ["BloodPressure", "BMI", "Insulin"]] = 0
    out = build_preprocessor().fit(X).transform(X)
    assert out.isna().sum().sum() == 0


def test_test_data_uses_training_statistics():
    train = make_train()
    test = train.iloc[:1].copy()          # the zero-glucose patient
    pipe = build_preprocessor().fit(train)
    out = pipe.transform(test)
    assert out.iloc[0]["Glucose"] == train.loc[train["Glucose"] > 0, "Glucose"].median()


def test_engineered_features_are_off_by_default():
    X = make_train()
    assert list(build_preprocessor().fit_transform(X).columns) == list(X.columns)
    with_feats = build_preprocessor(engineered_features=True).fit_transform(X)
    assert "Glucose_BMI" in with_feats.columns
