from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


def create_date_features(df: pd.DataFrame, date_columns: list[str]) -> pd.DataFrame:
    featured = df.copy()
    for column in date_columns:
        values = pd.to_datetime(featured[column], errors="coerce")
        featured[f"{column}_year"] = values.dt.year
        featured[f"{column}_month"] = values.dt.month
        featured[f"{column}_dayofweek"] = values.dt.dayofweek
    return featured


def encode_categoricals(df: pd.DataFrame, max_cardinality: int = 20) -> pd.DataFrame:
    categorical = [
        column
        for column in df.select_dtypes(exclude=np.number).columns
        if df[column].nunique(dropna=True) <= max_cardinality
    ]
    if not categorical:
        return df.copy()
    return pd.get_dummies(df, columns=categorical, dummy_na=True)


def scale_numeric(df: pd.DataFrame) -> pd.DataFrame:
    scaled = df.copy()
    numeric = list(scaled.select_dtypes(include=np.number).columns)
    if numeric:
        scaled[numeric] = StandardScaler().fit_transform(scaled[numeric].fillna(scaled[numeric].median()))
    return scaled


def create_interactions(df: pd.DataFrame, limit: int = 3) -> pd.DataFrame:
    featured = df.copy()
    numeric = list(featured.select_dtypes(include=np.number).columns[:limit])
    for idx, left in enumerate(numeric):
        for right in numeric[idx + 1 :]:
            featured[f"{left}_x_{right}"] = featured[left] * featured[right]
    return featured


def create_text_features(df: pd.DataFrame, text_column: str, max_features: int = 10) -> pd.DataFrame:
    featured = df.copy()
    texts = featured[text_column].fillna("").astype(str)
    featured[f"{text_column}_char_count"] = texts.str.len()
    featured[f"{text_column}_word_count"] = texts.str.split().map(len)
    if texts.str.strip().astype(bool).sum() >= 2:
        vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
        matrix = vectorizer.fit_transform(texts)
        for index, term in enumerate(vectorizer.get_feature_names_out()):
            featured[f"tfidf_{text_column}_{term}"] = matrix[:, index].toarray().ravel()
    return featured


def feature_suggestions(df: pd.DataFrame, date_columns: list[str], text_columns: list[str], ml_required: bool) -> pd.DataFrame:
    rows = []
    if list(df.select_dtypes(exclude=np.number).columns):
        rows.append(
            {
                "suggestion": "Encode categorical variables",
                "why": "Most scikit-learn models need numerical input.",
                "needed_for": "Linear models, SVM, KNN, neural networks",
                "risk_if_skipped": "Training may fail or categories may be ignored.",
                "tool": "pandas.get_dummies / OneHotEncoder",
            }
        )
    if list(df.select_dtypes(include=np.number).columns):
        rows.append(
            {
                "suggestion": "Scale numerical features",
                "why": "Distance-based and gradient-based models are sensitive to feature scale.",
                "needed_for": "KNN, SVM, logistic regression, neural networks",
                "risk_if_skipped": "Large-scale columns can dominate model learning.",
                "tool": "sklearn.preprocessing.StandardScaler",
            }
        )
    if date_columns:
        rows.append(
            {
                "suggestion": "Create date-based features",
                "why": "Models usually need year, month, weekday, or recency instead of raw dates.",
                "needed_for": "Trend analysis, forecasting, supervised ML",
                "risk_if_skipped": "Time patterns may be hidden.",
                "tool": "pandas datetime accessors",
            }
        )
    if text_columns:
        rows.append(
            {
                "suggestion": "Create text features",
                "why": "Text must be transformed into numeric signals before modeling.",
                "needed_for": "NLP, text classification, search, sentiment",
                "risk_if_skipped": "Models cannot learn from raw text.",
                "tool": "TfidfVectorizer / CountVectorizer",
            }
        )
    if ml_required and len(df.select_dtypes(include=np.number).columns) >= 2:
        rows.append(
            {
                "suggestion": "Create interaction features",
                "why": "Interactions capture combined effects between numeric variables.",
                "needed_for": "Linear models and interpretable feature exploration",
                "risk_if_skipped": "Some relationships may remain under-modeled.",
                "tool": "pandas vectorized arithmetic",
            }
        )
    return pd.DataFrame(rows)
