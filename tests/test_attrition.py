"""Tests with a small generated CSV (the Kaggle dataset is not part of the repository)."""
import numpy as np
import pandas as pd
import pytest

from attrition.data import BINARY, NOMINAL, NUMERIC, ORDINAL, TARGET, encode, load


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 60
    d = {"Employee ID": np.arange(n), TARGET: rng.choice(["Stayed", "Left"], n)}
    for c in NUMERIC:
        d[c] = rng.integers(1, 60, n)
    d["Company Tenure"] = d["Years at Company"] + rng.integers(0, 30, n)
    for c, levels in ORDINAL.items():
        d[c] = rng.choice(levels, n)
    for c in BINARY:
        d[c] = rng.choice(["Yes", "No"], n)
    d["Gender"] = rng.choice(["Male", "Female"], n)
    d["Job Role"] = rng.choice(["Education", "Finance", "Healthcare", "Media", "Technology"], n)
    d["Marital Status"] = rng.choice(["Single", "Married", "Divorced"], n)
    return pd.DataFrame(d)


@pytest.fixture
def csv(frame, tmp_path):
    p = tmp_path / "emp.csv"
    frame.to_csv(p, index=False)
    return str(p)


def test_load_and_encode(csv):
    df = load(csv)
    X, y = encode(df)
    assert len(X) == len(y) == 60 and set(y.unique()) <= {0, 1}
    assert X.select_dtypes(exclude="number").empty and X.isna().sum().sum() == 0
    assert (y == (df[TARGET] == "Left")).all()


def test_one_hot_columns(frame):
    X, _ = encode(frame)
    for col, levels in ORDINAL.items():
        cols = [f"{col}_{lv}" for lv in levels[1:]]
        assert all(c in X for c in cols) and f"{col}_{levels[0]}" not in X
        assert (X[cols].sum(axis=1) == (frame[col] != levels[0]).astype(int)).all()


def test_engineered_features(frame):
    X, _ = encode(frame)
    assert (X["Start Age"] == frame["Age"] - frame["Years at Company"]).all()
    assert (X["Years per Promotion"] == frame["Years at Company"] / (frame["Number of Promotions"] + 1)).all()


def test_bad_values_rejected(frame, tmp_path):
    bad = frame.copy()
    bad.loc[0, "Job Level"] = "Intern"
    p = tmp_path / "bad.csv"
    bad.to_csv(p, index=False)
    with pytest.raises(ValueError, match="Job Level"):
        load(str(p))
    bad2 = frame.copy()
    bad2.loc[0, TARGET] = "Maybe"
    bad2.to_csv(p, index=False)
    with pytest.raises(ValueError):
        load(str(p))


def test_predict_roundtrip(frame, tmp_path):
    import joblib
    from sklearn.linear_model import LogisticRegression

    from attrition.predict import predict

    X, y = encode(frame)
    path = tmp_path / "m.joblib"
    joblib.dump({"model": LogisticRegression(max_iter=500).fit(X, y), "features": list(X.columns), "name": "t"}, path)
    out = predict(str(path), frame.drop(columns=TARGET).head(7))
    assert len(out) == 7 and out["probability_left"].between(0, 1).all()


def test_single_row_encodes_to_same_columns(frame):
    X_full, _ = encode(frame)
    X_one, _ = encode(frame.head(1))
    assert list(X_one.columns) == list(X_full.columns)
