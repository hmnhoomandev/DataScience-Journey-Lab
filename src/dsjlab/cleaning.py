from __future__ import annotations

import re

import numpy as np
import pandas as pd


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.copy()
    renamed.columns = [
        re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z]+", "_", column.strip().lower())).strip("_")
        for column in renamed.columns
    ]
    return renamed


def handle_missing(df: pd.DataFrame, strategy: str, custom_value: str = "") -> pd.DataFrame:
    cleaned = df.copy()
    if strategy == "Keep missing values":
        return cleaned
    if strategy == "Remove rows":
        return cleaned.dropna()
    for column in cleaned.columns:
        if cleaned[column].isna().sum() == 0:
            continue
        if strategy == "Fill with mean" and pd.api.types.is_numeric_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].fillna(cleaned[column].mean())
        elif strategy == "Fill with median" and pd.api.types.is_numeric_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
        elif strategy == "Fill with mode":
            mode = cleaned[column].mode(dropna=True)
            cleaned[column] = cleaned[column].fillna(mode.iloc[0] if not mode.empty else custom_value)
        elif strategy == "Fill with custom value":
            cleaned[column] = cleaned[column].fillna(custom_value)
        elif pd.api.types.is_numeric_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
        else:
            mode = cleaned[column].mode(dropna=True)
            cleaned[column] = cleaned[column].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    return cleaned


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().copy()


def drop_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(axis=1, how="all").copy()


def parse_dates(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    converted = df.copy()
    for column in columns:
        converted[column] = pd.to_datetime(converted[column], errors="coerce")
    return converted


def convert_numeric_like(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    converted = df.copy()
    for column in columns:
        converted[column] = pd.to_numeric(converted[column], errors="coerce")
    return converted


def treat_outliers(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    cleaned = df.copy()
    numeric = cleaned.select_dtypes(include=np.number)
    if numeric.empty or strategy == "Keep outliers":
        return cleaned
    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    if strategy == "Remove outlier rows":
        mask = ~((numeric < lower) | (numeric > upper)).any(axis=1)
        return cleaned.loc[mask].copy()
    if strategy == "Cap outliers":
        for column in numeric.columns:
            cleaned[column] = cleaned[column].clip(lower[column], upper[column])
    return cleaned


def normalize_text_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    normalized = df.copy()
    for column in columns:
        normalized[column] = normalized[column].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    return normalized
