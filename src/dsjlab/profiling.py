from __future__ import annotations

import numpy as np
import pandas as pd


def profile_dataframe(df: pd.DataFrame) -> dict[str, object]:
    numeric = df.select_dtypes(include=np.number)
    missing = df.isna().sum().sort_values(ascending=False)
    duplicate_count = int(df.duplicated().sum())
    profile = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": list(numeric.columns),
        "categorical_columns": list(df.select_dtypes(exclude=np.number).columns),
        "missing": missing[missing > 0].to_dict(),
        "duplicates": duplicate_count,
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / 1_000_000), 3),
    }
    if not numeric.empty:
        std = numeric.std(ddof=0).replace(0, np.nan)
        z_scores = ((numeric - numeric.mean()) / std).abs()
        q1 = numeric.quantile(0.25)
        q3 = numeric.quantile(0.75)
        iqr = q3 - q1
        iqr_outliers = (numeric < (q1 - 1.5 * iqr)) | (numeric > (q3 + 1.5 * iqr))
        profile["outlier_counts"] = iqr_outliers.sum().astype(int).to_dict()
        profile["zscore_outlier_counts"] = z_scores.gt(3).sum().fillna(0).astype(int).to_dict()
        profile["numeric_summary"] = numeric.describe().round(3)
        profile["correlation_matrix"] = numeric.corr(numeric_only=True).round(3)
    else:
        profile["outlier_counts"] = {}
        profile["zscore_outlier_counts"] = {}
        profile["numeric_summary"] = pd.DataFrame()
        profile["correlation_matrix"] = pd.DataFrame()
    return profile


def recommended_actions(df: pd.DataFrame) -> list[dict[str, str]]:
    actions: list[dict[str, str]] = []
    missing_rates = df.isna().mean()
    for column, rate in missing_rates[missing_rates > 0].sort_values(ascending=False).items():
        if pd.api.types.is_numeric_dtype(df[column]):
            recommendation = "Median imputation"
            why = "Median is more robust than mean when numeric columns contain skew or outliers."
        else:
            recommendation = "Explicit 'Unknown' category"
            why = "Preserves records while making missingness visible to analysis and models."
        actions.append(
            {
                "issue": f"{column} has {rate:.1%} missing values",
                "recommendation": recommendation,
                "why": why,
                "alternatives": "Drop rows, model-based imputation, keep missing values for tree models",
            }
        )
    if df.duplicated().sum() > 0:
        actions.append(
            {
                "issue": f"{int(df.duplicated().sum())} duplicate rows detected",
                "recommendation": "Review duplicate keys and remove confirmed accidental duplicates",
                "why": "Duplicates inflate counts and can bias KPI and model evaluation results.",
                "alternatives": "Keep valid repeated events, deduplicate by business key, aggregate repeated transactions",
            }
        )
    outliers = profile_dataframe(df).get("outlier_counts", {})
    for column, count in outliers.items():
        if count:
            actions.append(
                {
                    "issue": f"{column} has {count} potential IQR outliers",
                    "recommendation": "Investigate before removing or capping",
                    "why": "Outliers may be errors, fraud, premium customers, or rare operational events.",
                    "alternatives": "Winsorize, transform, segment, robust models, or keep with explanation",
                }
            )
    if not actions:
        actions.append(
            {
                "issue": "No critical quality issue detected in the first-pass scan",
                "recommendation": "Continue to exploratory analysis and validate with domain rules",
                "why": "Automated checks catch common issues, but business rules catch subtle defects.",
                "alternatives": "Add schema tests, compare against source system totals, profile by segment",
            }
        )
    return actions


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.drop_duplicates().copy()
    for column in cleaned.columns:
        if cleaned[column].isna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
        else:
            cleaned[column] = cleaned[column].fillna("Unknown")
    return cleaned
