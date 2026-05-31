from __future__ import annotations

import numpy as np
import pandas as pd


def health_score(df: pd.DataFrame) -> tuple[int, list[str]]:
    penalties = []
    missing_rate = float(df.isna().mean().mean()) if not df.empty else 1.0
    duplicate_rate = float(df.duplicated().mean()) if len(df) else 1.0
    numeric = df.select_dtypes(include=np.number)
    outlier_rate = 0.0
    if not numeric.empty:
        q1 = numeric.quantile(0.25)
        q3 = numeric.quantile(0.75)
        iqr = q3 - q1
        mask = (numeric < (q1 - 1.5 * iqr)) | (numeric > (q3 + 1.5 * iqr))
        outlier_rate = float(mask.mean().mean())
    score = 100
    score -= min(35, int(missing_rate * 100))
    score -= min(25, int(duplicate_rate * 100))
    score -= min(20, int(outlier_rate * 100))
    if df.shape[0] < 30:
        score -= 10
        penalties.append("Small sample size limits statistical confidence.")
    if missing_rate > 0:
        penalties.append(f"Overall missingness is {missing_rate:.1%}.")
    if duplicate_rate > 0:
        penalties.append(f"Duplicate row rate is {duplicate_rate:.1%}.")
    if outlier_rate > 0:
        penalties.append(f"Numeric outlier signal is {outlier_rate:.1%}.")
    if not penalties:
        penalties.append("No major automated quality risk detected.")
    return max(0, min(100, score)), penalties


def schema_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in df.columns:
        series = df[column]
        rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "missing_rate": round(float(series.isna().mean()), 4),
                "unique": int(series.nunique(dropna=True)),
                "sample_values": ", ".join(series.dropna().astype(str).head(3).tolist()),
            }
        )
    return pd.DataFrame(rows)


def kpi_candidates(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include=np.number)
    rows = []
    for column in numeric.columns:
        series = numeric[column].dropna()
        if series.empty:
            continue
        rows.append(
            {
                "kpi": column,
                "mean": round(float(series.mean()), 3),
                "median": round(float(series.median()), 3),
                "min": round(float(series.min()), 3),
                "max": round(float(series.max()), 3),
                "business_read": _business_read(column),
            }
        )
    return pd.DataFrame(rows)


def business_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    insights: list[dict[str, str]] = []
    numeric = df.select_dtypes(include=np.number)
    categorical = df.select_dtypes(exclude=np.number)
    if not numeric.empty:
        variances = numeric.var(numeric_only=True).sort_values(ascending=False)
        if not variances.empty:
            top = variances.index[0]
            insights.append(
                {
                    "finding": f"{top} has the highest numeric spread.",
                    "why_it_matters": "High spread can reveal segmentation opportunities, risk, or inconsistent process behavior.",
                    "next_action": "Slice this metric by categorical dimensions and inspect outliers before making recommendations.",
                }
            )
    if len(numeric.columns) >= 2:
        corr = numeric.corr(numeric_only=True).abs()
        pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().sort_values(ascending=False)
        if not pairs.empty:
            (left, right), value = pairs.index[0], float(pairs.iloc[0])
            insights.append(
                {
                    "finding": f"{left} and {right} have the strongest observed correlation ({value:.2f}).",
                    "why_it_matters": "Correlation can guide feature selection and stakeholder hypotheses, but it is not causation.",
                    "next_action": "Validate with domain knowledge, time ordering, and segment-level analysis.",
                }
            )
    for column in categorical.columns[:3]:
        counts = df[column].astype(str).value_counts(dropna=False)
        if not counts.empty:
            leader = counts.index[0]
            share = counts.iloc[0] / len(df)
            insights.append(
                {
                    "finding": f"{column} is concentrated in '{leader}' ({share:.1%} of records).",
                    "why_it_matters": "Dominant categories can bias aggregate KPIs and model behavior.",
                    "next_action": "Compare metrics across categories before relying on overall averages.",
                }
            )
    return insights or [
        {
            "finding": "The dataset needs more domain context before strong business claims are made.",
            "why_it_matters": "Professional analysts separate observed facts from interpretation.",
            "next_action": "Define the business question, target stakeholder, and decision threshold.",
        }
    ]


def chart_recommendations(df: pd.DataFrame) -> list[dict[str, str]]:
    numeric = list(df.select_dtypes(include=np.number).columns)
    categorical = list(df.select_dtypes(exclude=np.number).columns)
    recs = []
    if numeric:
        recs.append({"chart": "Histogram + box plot", "columns": numeric[0], "reason": "Understand distribution, skew, and outliers."})
    if numeric and categorical:
        recs.append({"chart": "Segmented bar chart", "columns": f"{categorical[0]} vs {numeric[0]}", "reason": "Compare KPI behavior across groups."})
    if len(numeric) >= 2:
        recs.append({"chart": "Scatter plot", "columns": f"{numeric[0]} vs {numeric[1]}", "reason": "Inspect relationships and nonlinear patterns."})
    return recs


def _business_read(column: str) -> str:
    lower = column.lower()
    if any(term in lower for term in ["revenue", "sales", "spend", "price", "cost", "profit"]):
        return "Financial KPI candidate"
    if any(term in lower for term in ["churn", "fraud", "default", "label", "target"]):
        return "Outcome or target candidate"
    if any(term in lower for term in ["age", "tenure", "months", "days"]):
        return "Customer or lifecycle feature"
    return "Operational metric or model feature"
