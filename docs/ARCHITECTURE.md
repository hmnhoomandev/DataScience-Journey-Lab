# Architecture

The application uses a modular Streamlit architecture.

## Entry Point

`app.py` calls `src.dsjlab.ui.render_app()`.

## Core Modules

- `content.py`: workflow definitions, learning-step content, tool decisions, interview topics, and comparisons.
- `data_sources.py`: sample data creation and loaders for files, documents, images, SQLite, URLs, and API endpoints.
- `profiling.py`: dataframe profiling, quality recommendations, duplicate checks, missing-value guidance, and cleaning.
- `ml_lab.py`: scikit-learn preprocessing pipelines, problem-type inference, and model comparison.
- `nlp_lab.py`: tokenization, bag-of-words, TF-IDF, and keyword summaries.
- `reports.py`: HTML, DOCX, and PDF report export helpers.
- `ui.py`: Streamlit navigation, panels, dashboards, charts, and module screens.

## Design Principles

- Keep the application runnable without paid APIs.
- Prefer transparent baseline models before complex AI systems.
- Explain tool selection and alternatives at each major decision.
- Use defensive optional imports for document and image processing.
- Keep report generation local and reproducible.
