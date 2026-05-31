from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd


def detect_dataset_type(df: pd.DataFrame) -> str:
    date_cols = detect_date_columns(df)
    text_cols = detect_text_columns(df)
    numeric_cols = list(df.select_dtypes(include=np.number).columns)
    categorical_cols = list(df.select_dtypes(exclude=np.number).columns)
    if len(text_cols) > 0 and len(numeric_cols) <= 2:
        return "Text or document"
    if len(date_cols) > 0 and len(numeric_cols) > 0:
        return "Time-series or mixed tabular"
    if numeric_cols and categorical_cols:
        return "Mixed tabular"
    if numeric_cols:
        return "Tabular numeric"
    return "Tabular categorical/text"


def detect_date_columns(df: pd.DataFrame) -> list[str]:
    candidates: list[str] = []
    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            candidates.append(column)
            continue
        name_hint = any(term in column.lower() for term in ["date", "time", "created", "updated", "year"])
        if not name_hint:
            continue
        sample = df[column].dropna().astype(str).head(20)
        if sample.empty:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.7:
            candidates.append(column)
    return candidates


def detect_text_columns(df: pd.DataFrame) -> list[str]:
    text_cols: list[str] = []
    for column in df.select_dtypes(exclude=np.number).columns:
        sample = df[column].dropna().astype(str)
        if sample.empty:
            continue
        avg_words = sample.head(100).map(lambda value: len(re.findall(r"\w+", value))).mean()
        avg_length = sample.head(100).map(len).mean()
        if avg_words >= 4 or avg_length >= 35:
            text_cols.append(column)
    return text_cols


def diagnostic_panel(df: pd.DataFrame) -> dict[str, object]:
    missing = df.isna().sum()
    empty_columns = [column for column in df.columns if df[column].isna().all()]
    high_cardinality = [
        column for column in df.columns if df[column].nunique(dropna=True) > max(20, int(len(df) * 0.5))
    ]
    possible_ids = [
        column
        for column in df.columns
        if column.lower().endswith("id") or df[column].nunique(dropna=True) == len(df)
    ]
    possible_targets = [
        column
        for column in df.columns
        if column.lower() in {"target", "label", "class", "churn", "fraud", "default", "outcome"}
        or df[column].nunique(dropna=True) <= 10
    ]
    inconsistent_types = []
    for column in df.select_dtypes(include="object").columns:
        sample = df[column].dropna().astype(str).head(100)
        numeric_like = pd.to_numeric(sample, errors="coerce").notna().mean() if not sample.empty else 0
        if numeric_like >= 0.8:
            inconsistent_types.append(column)
    numeric = list(df.select_dtypes(include=np.number).columns)
    categorical = list(df.select_dtypes(exclude=np.number).columns)
    date_columns = detect_date_columns(df)
    text_columns = detect_text_columns(df)
    return {
        "dataset_type": detect_dataset_type(df),
        "missing_values": missing[missing > 0].to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "empty_columns": empty_columns,
        "high_cardinality_columns": high_cardinality,
        "possible_id_columns": possible_ids,
        "possible_target_columns": possible_targets,
        "inconsistent_type_columns": inconsistent_types,
        "numerical_columns": numeric,
        "categorical_columns": categorical,
        "date_columns": date_columns,
        "text_columns": text_columns,
    }


def assessment_messages(diagnostics: dict[str, object], total_rows: int) -> list[str]:
    messages = []
    for column, count in dict(diagnostics["missing_values"]).items():
        rate = count / total_rows if total_rows else 0
        messages.append(f"The column {column} has {rate:.1%} missing values. This may affect analysis and model performance.")
    duplicates = int(diagnostics["duplicate_rows"])
    if duplicates:
        messages.append(f"The dataset contains {duplicates} duplicate rows. Duplicates may inflate KPI counts and model confidence.")
    for column in diagnostics["empty_columns"]:
        messages.append(f"The column {column} is empty and should usually be removed.")
    for column in diagnostics["inconsistent_type_columns"]:
        messages.append(f"The column {column} looks numeric but is stored as text. Type conversion may be useful.")
    if not messages:
        messages.append("No critical first-pass data quality issue was detected. Continue with EDA and domain validation.")
    return messages


def recommend_workflow(role: str, goals: list[str], diagnostics: dict[str, object]) -> list[str]:
    steps = ["Data Loading", "Initial Assessment"]
    has_quality_issue = bool(diagnostics["missing_values"] or diagnostics["duplicate_rows"] or diagnostics["empty_columns"])
    if has_quality_issue or any(goal in goals for goal in ["Clean my data", "Find missing values", "Find duplicates", "Find outliers"]):
        steps.append("Data Cleaning")
    steps.append("Exploratory Data Analysis")
    if any(goal in goals for goal in ["Create charts", "Create dashboards", "Find business insights", "Analyze trends", "Compare groups"]):
        steps.extend(["Visualization", "Business Insights"])
    ml_goals = {
        "Predict a numeric value",
        "Classify categories",
        "Segment customers or records",
        "Detect anomalies",
        "Build a machine learning model",
        "Compare multiple models",
        "Evaluate model performance",
        "Generate predictions for new data",
    }
    if role in {"Data Scientist", "Machine Learning Practitioner"} or ml_goals.intersection(goals):
        steps.extend(["Feature Engineering", "Model Selection", "Model Training", "Model Evaluation", "Prediction Interface"])
    if diagnostics["text_columns"] or any("text" in goal.lower() or "Sentiment" in goal for goal in goals):
        steps.append("NLP Analysis")
    if role == "Deep Learning Practitioner" or any(goal in goals for goal in ["Build neural network", "Image classification", "Text sequence modeling"]):
        steps.append("Deep Learning Decision")
    steps.append("Final Report")
    return list(dict.fromkeys(steps))
