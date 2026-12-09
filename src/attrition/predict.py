"""Predict the probability of leaving for employees in a CSV (same columns as the dataset, Attrition optional).

    python -m attrition.predict --model models/best_model.joblib --csv employees.csv
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from .data import TARGET, encode


def predict(model_path: str, employees: pd.DataFrame) -> pd.DataFrame:
    bundle = joblib.load(model_path)
    df = employees.copy()
    if TARGET not in df:
        df[TARGET] = "Stayed"          # placeholder so encode() can run; not used for prediction
    X, _ = encode(df)
    out = employees.copy()
    out["probability_left"] = bundle["model"].predict_proba(X[bundle["features"]])[:, 1]
    out["prediction"] = (out["probability_left"] >= 0.5).map({True: "Left", False: "Stayed"})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Predict employee attrition")
    p.add_argument("--model", default="models/best_model.joblib")
    p.add_argument("--csv", required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    res = predict(a.model, pd.read_csv(a.csv))
    cols = [c for c in ["Employee ID", "Job Level", "Marital Status", "probability_left", "prediction"] if c in res]
    print(res[cols].round(3).to_string(index=False))
    if a.out:
        res.to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
