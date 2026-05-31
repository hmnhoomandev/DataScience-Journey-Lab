# Technical Decisions

## Streamlit

Selected because it allows rapid delivery of data apps with interactive controls, charts, and file upload support. It is appropriate for portfolio applications, internal tools, and educational products.

Alternatives: Dash, FastAPI with React, Panel, Shiny for Python.

## Pandas

Selected as the default dataframe tool because it is widely adopted, readable, and excellent for small-to-medium exploratory workflows.

Alternatives: Polars, DuckDB, Dask, PySpark.

Enterprise alternatives: Snowflake, BigQuery, Databricks.

## scikit-learn

Selected for classical machine learning baselines because it has a consistent API, strong preprocessing pipelines, and clear metrics.

Alternatives: XGBoost, LightGBM, CatBoost, TensorFlow, PyTorch.

## Fallback Educational Mode

The product does not require an API key. This avoids hardcoded secrets and keeps the learning experience available on any local machine.
