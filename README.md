## 🚧 Project Status

This project is currently under active development and is not yet complete.

New features, improvements, and refinements are being added continuously as part of my learning journey in Data Analytics, Data Science, Machine Learning, and AI Engineering.

The current version represents an ongoing work-in-progress, and the architecture, functionality, and documentation may evolve over time.

Feedback, suggestions, and contributions are always welcome.

# Data Science Journey Lab

AI-Powered Interactive Data Analyst & Data Scientist Simulator.

Data Science Journey Lab is a Streamlit platform that teaches and performs professional analytics workflows on real user data. It combines a guided role-and-goal wizard, dataset loading, profiling, data quality recommendations, user-confirmed cleaning, exploratory analysis, feature engineering, machine learning, NLP exploration, tool decision explanations, journey history, career mapping, and downloadable professional reports.

## Why This Project Exists

Most portfolio projects show charts or a model score. This project simulates how analytics and AI work happens inside companies: every step explains what happened, why it matters, which tool was selected, what alternatives exist, and what a professional team would consider next.

## Features

- Data Analyst Journey with profiling, quality checks, EDA, KPI discovery, and business insight guidance.
- Guided Journey from user goal to data source, assessment, recommended workflow, decisions, outputs, audit trail, and final report.
- Interactive cleaning that asks before important changes and records before/after state.
- Data Scientist Journey with target selection, model comparison, evaluation, explainability prompts, and deployment readiness thinking.
- Machine Learning Lab for regression and classification baselines using scikit-learn.
- Unsupervised learning with clustering, PCA projection, and anomaly detection.
- Deep Learning Lab that explains dense networks, CNNs, RNNs, LSTMs, GRUs, autoencoders, transfer learning, TensorFlow, Keras, and PyTorch use cases.
- NLP Lab with tokenization, bag of words, TF-IDF, and keyword extraction.
- Persistent AI Mentor panel with fallback educational guidance when no API key exists.
- Interview Preparation Center with analyst and scientist questions.
- Tool Comparison Center for common professional technology choices.
- Career Development Center that maps workflow tasks to data roles.
- Report Generator with HTML, DOCX, and PDF downloads.
- Journey History / Audit Trail with timestamp, user decision, action, tool, before/after dataset shape, explanation, and output.
- Source support for CSV, Excel, JSON, PDF, Word, images, URL/API data, SQLite, and built-in sample datasets.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app works without an AI API key. Copy `.env.example` to `.env` only when you want to configure optional AI provider settings.

## Project Structure

```text
app.py
src/dsjlab/
  assessment.py
  cleaning.py
  content.py
  data_sources.py
  features.py
  guided_journey.py
  history.py
  ml_lab.py
  nlp_lab.py
  profiling.py
  reports.py
  ui.py
docs/
sample_data/
tests/
notebooks/
assets/
reports/
```

The repository also contains placeholder architecture folders under `src/` for larger future decomposition into UI, workflow, ingestion, assessment, cleaning, EDA, feature engineering, modeling, deep learning, NLP, mentor, reporting, history, and utilities.

## Portfolio Skills Demonstrated

Python, Streamlit, pandas, scikit-learn, NLP feature extraction, product thinking, workflow design, educational UX, report generation, modular software architecture, and GitHub-ready documentation.
