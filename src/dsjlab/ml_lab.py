from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


REGRESSION_MODELS = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=5000),
    "ElasticNet": ElasticNet(max_iter=5000),
    "Random Forest": RandomForestRegressor(n_estimators=120, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

CLASSIFICATION_MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42),
    "SVM": SVC(probability=True),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}


def infer_problem_type(target: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(target) and target.nunique(dropna=True) > 10:
        return "Regression"
    return "Classification"


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_features = list(features.select_dtypes(include=np.number).columns)
    categorical_features = list(features.select_dtypes(exclude=np.number).columns)
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric_features),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical_features),
        ],
        sparse_threshold=0,
    )


def train_models(df: pd.DataFrame, target_column: str, selected_models: list[str] | None = None) -> tuple[str, pd.DataFrame]:
    data = df.dropna(subset=[target_column]).copy()
    if data[target_column].nunique() < 2:
        raise ValueError("Target column must contain at least two distinct values.")
    X = data.drop(columns=[target_column])
    if X.empty:
        raise ValueError("At least one feature column is required.")
    y = data[target_column]
    problem_type = infer_problem_type(y)
    models = REGRESSION_MODELS if problem_type == "Regression" else CLASSIFICATION_MODELS
    if selected_models:
        models = {name: model for name, model in models.items() if name in selected_models}
    if not models:
        raise ValueError("No compatible models were selected.")
    test_size = 0.35 if len(data) < 30 else 0.2
    stratify = y if problem_type == "Classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify)
    rows = []
    for name, estimator in models.items():
        try:
            pipeline = Pipeline([("prep", build_preprocessor(X)), ("model", clone(estimator))])
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
        except Exception as exc:
            rows.append({"model": name, "status": f"Skipped: {exc}"})
            continue
        if problem_type == "Regression":
            rows.append(
                {
                    "model": name,
                    "MAE": round(mean_absolute_error(y_test, predictions), 4),
                    "RMSE": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 4),
                    "R2": round(r2_score(y_test, predictions), 4),
                    "status": "Trained",
                }
            )
        else:
            rows.append(
                {
                    "model": name,
                    "Accuracy": round(accuracy_score(y_test, predictions), 4),
                    "Precision": round(precision_score(y_test, predictions, average="weighted", zero_division=0), 4),
                    "Recall": round(recall_score(y_test, predictions, average="weighted", zero_division=0), 4),
                    "F1": round(f1_score(y_test, predictions, average="weighted", zero_division=0), 4),
                    "ROC_AUC": _safe_roc_auc(pipeline, X_test, y_test),
                    "status": "Trained",
                }
            )
    results = pd.DataFrame(rows)
    if problem_type == "Regression" and "RMSE" in results:
        results = results.sort_values("RMSE", ascending=True, na_position="last")
    elif "F1" in results:
        results = results.sort_values("F1", ascending=False, na_position="last")
    return problem_type, results.reset_index(drop=True)


def model_options(problem_type: str) -> list[str]:
    if problem_type == "Regression":
        return list(REGRESSION_MODELS)
    if problem_type == "Classification":
        return list(CLASSIFICATION_MODELS)
    return list(REGRESSION_MODELS) + list(CLASSIFICATION_MODELS)


def _safe_roc_auc(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> float | None:
    try:
        if len(pd.Series(y_test).unique()) != 2:
            return None
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        return round(float(roc_auc_score(y_test, probabilities)), 4)
    except Exception:
        return None


def unsupervised_summary(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    numeric = df.select_dtypes(include=np.number).dropna(axis=1, how="all")
    if numeric.shape[1] == 0 or numeric.shape[0] < 3:
        raise ValueError("Unsupervised analysis requires at least three rows and one numeric column.")
    prepared = SimpleImputer(strategy="median").fit_transform(numeric)
    scaled = StandardScaler().fit_transform(prepared)
    k = min(3, len(numeric))
    clusters = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)
    dbscan = DBSCAN(eps=1.5, min_samples=max(2, min(5, len(numeric) // 3))).fit_predict(scaled)
    pca_components = min(2, scaled.shape[1])
    pca_values = PCA(n_components=pca_components, random_state=42).fit_transform(scaled)
    iso = IsolationForest(random_state=42, contamination="auto").fit_predict(scaled)
    lof = LocalOutlierFactor(n_neighbors=max(2, min(20, len(numeric) - 1))).fit_predict(scaled)
    projection = pd.DataFrame({"pc1": pca_values[:, 0], "cluster": clusters, "dbscan": dbscan, "isolation_forest": iso, "local_outlier_factor": lof})
    projection["pc2"] = pca_values[:, 1] if pca_components == 2 else 0.0
    cluster_profile = pd.DataFrame(prepared, columns=numeric.columns).assign(cluster=clusters).groupby("cluster").mean().round(3).reset_index()
    return {"projection": projection, "cluster_profile": cluster_profile}
