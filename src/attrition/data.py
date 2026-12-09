"""Load the Employee Attrition CSV and encode it for modelling."""
from __future__ import annotations

import pandas as pd

TARGET = "Attrition"   # 1 = Left, 0 = Stayed

# ordered categories (order used for validation and plots)
ORDINAL = {
    "Work-Life Balance": ["Poor", "Fair", "Good", "Excellent"],
    "Job Satisfaction": ["Low", "Medium", "High", "Very High"],
    "Performance Rating": ["Low", "Below Average", "Average", "High"],
    "Education Level": ["High School", "Associate Degree", "Bachelor’s Degree", "Master’s Degree", "PhD"],
    "Job Level": ["Entry", "Mid", "Senior"],
    "Company Size": ["Small", "Medium", "Large"],
    "Company Reputation": ["Poor", "Fair", "Good", "Excellent"],
    "Employee Recognition": ["Low", "Medium", "High", "Very High"],
}
BINARY = ["Overtime", "Remote Work", "Leadership Opportunities", "Innovation Opportunities"]  # Yes / No
NOMINAL = {  # fixed levels, so one row encodes to the same columns as the full dataset
    "Gender": ["Female", "Male"],
    "Job Role": ["Education", "Finance", "Healthcare", "Media", "Technology"],
    "Marital Status": ["Divorced", "Married", "Single"],
}
NUMERIC = ["Age", "Years at Company", "Monthly Income", "Number of Promotions", "Distance from Home",
           "Number of Dependents", "Company Tenure"]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = ["Employee ID", TARGET] + NUMERIC + list(ORDINAL) + BINARY + list(NOMINAL)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if not set(df[TARGET].unique()) <= {"Stayed", "Left"}:
        raise ValueError("Attrition must be 'Stayed' or 'Left'")
    for col, levels in {**ORDINAL, **NOMINAL}.items():
        unknown = set(df[col].unique()) - set(levels)
        if unknown:
            raise ValueError(f"Unexpected values in {col}: {unknown}")
    return df


def encode(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features (all numeric) and target (1 = Left)."""
    X = df[NUMERIC].copy()
    # One-hot for every category, including the ordered ones: in this data attrition does not change
    # monotonically with them (e.g. "Very High" job satisfaction has more attrition than "High"),
    # so an ordinal 0..k code would mislead linear models (tested: Logistic Regression AUC 0.829 vs 0.842).
    for col, levels in {**ORDINAL, **NOMINAL}.items():   # first level dropped
        for level in levels[1:]:
            X[f"{col}_{level}"] = (df[col] == level).astype(int)
    for col in BINARY:
        X[col] = (df[col] == "Yes").astype(int)
    # a few engineered features
    X["Start Age"] = df["Age"] - df["Years at Company"]
    X["Years per Promotion"] = df["Years at Company"] / (df["Number of Promotions"] + 1)
    X["Company Share of Career"] = df["Years at Company"] / df["Company Tenure"]
    y = (df[TARGET] == "Left").astype(int)
    return X, y
