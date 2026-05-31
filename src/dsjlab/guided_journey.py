from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from .analytics import business_insights, chart_recommendations, health_score, kpi_candidates, schema_table
from .assessment import assessment_messages, diagnostic_panel, recommend_workflow
from .cleaning import (
    convert_numeric_like,
    drop_empty_columns,
    handle_missing,
    normalize_text_columns,
    parse_dates,
    remove_duplicates,
    standardize_column_names,
    treat_outliers,
)
from .data_sources import list_samples, load_sample, load_uploaded, load_url
from .features import (
    create_date_features,
    create_interactions,
    create_text_features,
    encode_categoricals,
    feature_suggestions,
    scale_numeric,
)
from .history import clear_history, history_dataframe, init_history, log_action
from .ml_lab import model_options, train_models, unsupervised_summary
from .nlp_lab import basic_nlp_report
from .profiling import profile_dataframe, recommended_actions
from .reports import docx_report, html_report, pdf_report_bytes


ROLE_OPTIONS = [
    "Data Analyst",
    "Data Scientist",
    "Machine Learning Practitioner",
    "Deep Learning Practitioner",
    "NLP Analyst",
    "AI Assistant / LLM Workflow Explorer",
    "I am not sure - help me choose",
]

GOAL_OPTIONS = [
    "Understand my dataset",
    "Clean my data",
    "Find missing values",
    "Find duplicates",
    "Find outliers",
    "Create charts",
    "Create dashboards",
    "Find business insights",
    "Compare groups",
    "Analyze trends",
    "Analyze sales or business performance",
    "Generate a professional data analysis report",
    "Predict a numeric value",
    "Classify categories",
    "Find patterns",
    "Segment customers or records",
    "Detect anomalies",
    "Build a machine learning model",
    "Compare multiple models",
    "Evaluate model performance",
    "Explain model decisions",
    "Generate predictions for new data",
    "Analyze text",
    "Extract entities",
    "Classify text",
    "Sentiment analysis",
    "Summarize documents",
    "Compare classical NLP and Transformer models",
    "Build neural network",
    "Image classification",
    "Text sequence modeling",
    "Compare TensorFlow and PyTorch",
    "Use CNN, RNN, LSTM or Transformer",
]


def render_guided_journey() -> None:
    init_history()
    _init_journey_state()
    st.markdown(
        """
        <div class='hero'>
            <div class='small-label'>Guided data journey</div>
            <h1>Start with a question. Finish with evidence.</h1>
            <p>This workspace loads real data, performs real analysis, records every decision, and explains the professional reasoning at each step.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tabs = st.tabs(["1 Role & Goal", "2 Data Source", "3 Assessment", "4 Workflow", "5 Actions", "6 Final Outputs"])
    with tabs[0]:
        _role_goal_step()
    with tabs[1]:
        _data_source_step()
    with tabs[2]:
        _assessment_step()
    with tabs[3]:
        _workflow_step()
    with tabs[4]:
        _actions_step()
    with tabs[5]:
        _outputs_step()


def render_home() -> None:
    st.markdown(
        """
        <div class='hero'>
            <div class='small-label'>AI-Powered Guided Data Analysis & Data Science Workspace</div>
            <h1>Data Science Journey Lab</h1>
            <p>A professional learning workspace for real data analysis, data science, machine learning, NLP, and reporting.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("What this application does")
        st.write(
            "It guides users from role and goal selection through real data ingestion, assessment, cleaning, EDA, feature engineering, modeling, evaluation, predictions, audit history, and final reports."
        )
        st.subheader("Who it is for")
        st.write("Data Analysts, Data Scientists, Machine Learning Practitioners, AI/Data learners, career changers, and portfolio builders.")
        st.subheader("What you will learn")
        st.write("Tool selection, data quality reasoning, analytical decision-making, model evaluation, business interpretation, and professional communication.")
    with right:
        st.subheader("Supported outputs")
        st.write("Data Analysis Report, Business Insights, Predictive Model, Classification Model, Clustering Result, NLP Analysis, Image/Document metadata analysis, Model Evaluation, and Portfolio Report.")
        st.subheader("Tools used")
        st.write("Streamlit, Pandas, NumPy, Plotly, scikit-learn, pdfplumber, PyMuPDF, python-docx, Pillow, requests, SQLite, and optional AI configuration through `.env`.")
        if st.button("Start New Data Journey", type="primary"):
            st.session_state["app_page"] = "Guided Journey"
            clear_history()
            st.rerun()


def render_journey_history() -> None:
    init_history()
    history = history_dataframe()
    st.subheader("Journey History / Audit Trail")
    if history.empty:
        st.info("No actions have been logged yet. Start a guided journey and each real operation will appear here.")
        return
    for index, row in history.iterrows():
        with st.expander(f"{index + 1}. {row['step_name']} - {row['timestamp']}", expanded=index == len(history) - 1):
            st.write("User decision:", row["user_decision"])
            st.write("Action performed:", row["action_performed"])
            st.write("Tool used:", row["tool_used"])
            st.write("Dataset before:", row["dataset_before"])
            st.write("Dataset after:", row["dataset_after"])
            st.write("Columns before:", ", ".join(row["columns_before"]))
            st.write("Columns after:", ", ".join(row["columns_after"]))
            st.write("Explanation:", row["explanation"])
            st.write("Output:", row["output"])


def _init_journey_state() -> None:
    defaults = {
        "role": ROLE_OPTIONS[0],
        "goals": ["Understand my dataset"],
        "goal_clarity": "I have a general idea",
        "source_type": "Use built-in sample dataset",
        "source_name": "",
        "df_original": None,
        "df_working": None,
        "diagnostics": None,
        "recommended_workflow": [],
        "model_results": None,
        "model_problem_type": None,
        "feature_df": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _role_goal_step() -> None:
    role = st.selectbox("What role do you want to simulate?", ROLE_OPTIONS, index=ROLE_OPTIONS.index(st.session_state["role"]))
    st.session_state["role"] = role
    if role == "I am not sure - help me choose":
        st.info(
            "Choose Data Analyst for cleaning, charts, KPIs, and reports. Choose Data Scientist for prediction and evaluation. Choose ML Practitioner for model comparison. Choose NLP Analyst for text. Choose Deep Learning Practitioner when neural networks are truly relevant."
        )
    goals = st.multiselect("What do you want to do with your data?", GOAL_OPTIONS, default=st.session_state["goals"])
    st.session_state["goals"] = goals
    st.session_state["goal_clarity"] = st.radio(
        "Do you already know your final goal?",
        ["Yes, I know exactly what I want", "I have a general idea", "I am not sure - guide me based on my data"],
        index=["Yes, I know exactly what I want", "I have a general idea", "I am not sure - guide me based on my data"].index(st.session_state["goal_clarity"]),
    )
    st.markdown("<div class='soft-panel'>Previous step: Welcome. Current step: role and goal discovery. Next step: data source selection.</div>", unsafe_allow_html=True)


def _data_source_step() -> None:
    source_notes = {
        "Upload CSV": "CSV is structured tabular data. Pandas reads it efficiently, but malformed delimiters and encodings can be limiting.",
        "Upload Excel": "Excel files are read with Pandas and openpyxl. Multiple sheets and merged cells may require manual review.",
        "Upload JSON": "JSON can be records or nested objects. Pandas handles flat records best.",
        "Upload Word document": "Word is document data. python-docx extracts paragraphs into text rows.",
        "Upload PDF": "PDF is document data. pdfplumber/PyMuPDF can extract text, but scanned PDFs need OCR.",
        "Upload Image": "Images are read with Pillow/OpenCV-style metadata. OCR would be an extension.",
        "Enter Website URL": "Requests fetches web CSV/JSON sources. HTML scraping is intentionally limited.",
        "Enter API Endpoint": "Requests fetches JSON/CSV API output. Authentication may be needed for private APIs.",
        "Connect to SQLite database": "sqlite3 and Pandas read tables from a local SQLite file.",
        "Use built-in sample dataset": "Samples let you test the workflow without uploading private data.",
    }
    options = list(source_notes)
    source = st.selectbox("How do you want to provide your data?", options, index=options.index(st.session_state["source_type"]))
    st.session_state["source_type"] = source
    st.info(source_notes[source])
    before = st.session_state.get("df_working")
    if source.startswith("Upload"):
        type_map = {
            "Upload CSV": ["csv"],
            "Upload Excel": ["xlsx", "xls"],
            "Upload JSON": ["json"],
            "Upload Word document": ["docx"],
            "Upload PDF": ["pdf"],
            "Upload Image": ["png", "jpg", "jpeg", "webp"],
            "Connect to SQLite database": ["db", "sqlite"],
        }
        uploaded = st.file_uploader("Provide your file", type=type_map.get(source, ["csv"]))
        if uploaded and st.button("Load uploaded data"):
            df = load_uploaded(uploaded)
            _set_data(df, uploaded.name, before, source)
    elif source in {"Enter Website URL", "Enter API Endpoint"}:
        url = st.text_input("Enter CSV or JSON URL/API endpoint")
        if st.button("Load remote data") and url:
            df = load_url(url)
            _set_data(df, url, before, source)
    elif source == "Connect to SQLite database":
        uploaded = st.file_uploader("Upload SQLite database", type=["db", "sqlite"])
        if uploaded and st.button("Load SQLite table"):
            df = load_uploaded(uploaded)
            _set_data(df, uploaded.name, before, source)
    else:
        sample = st.selectbox("Built-in sample dataset", list_samples())
        if st.button("Load sample dataset", type="primary"):
            df = load_sample(sample)
            _set_data(df, sample, before, source)
    df = st.session_state.get("df_working")
    if isinstance(df, pd.DataFrame):
        _show_ingestion_summary(df)


def _assessment_step() -> None:
    df = st.session_state.get("df_working")
    if not isinstance(df, pd.DataFrame):
        st.warning("Load data first.")
        return
    diagnostics = diagnostic_panel(df)
    st.session_state["diagnostics"] = diagnostics
    workflow = recommend_workflow(st.session_state["role"], st.session_state["goals"], diagnostics)
    st.session_state["recommended_workflow"] = workflow
    score, risks = health_score(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Detected data type", diagnostics["dataset_type"])
    c2.metric("Data health score", f"{score}/100")
    c3.metric("Recommended steps", len(workflow))
    st.subheader("Diagnostic Panel")
    st.dataframe(pd.DataFrame([(key, value) for key, value in diagnostics.items()], columns=["diagnostic", "value"]), use_container_width=True)
    st.subheader("Professional explanations")
    for message in assessment_messages(diagnostics, len(df)):
        st.markdown(f"<div class='risk-panel'>{message}</div>", unsafe_allow_html=True)
    st.subheader("Recommended path")
    st.write(" -> ".join(workflow))
    if st.button("Log assessment"):
        log_action("Initial Data Assessment", "User reviewed diagnostics", "Inspected real dataset quality and recommended workflow", "Pandas, NumPy", df, df, "The app detected columns, types, quality issues, and workflow fit from the loaded dataset.", f"{len(workflow)} workflow steps recommended.")


def _workflow_step() -> None:
    workflow = st.session_state.get("recommended_workflow") or ["Data Loading", "Initial Assessment", "Exploratory Data Analysis", "Final Report"]
    st.subheader("Interactive Workflow Builder")
    st.progress(min(1.0, len(history_dataframe()) / max(1, len(workflow))), text="Journey progress based on logged actions")
    for index, step in enumerate(workflow, start=1):
        with st.expander(f"{index}. {step}", expanded=index <= 2):
            st.write("What happens:", _step_explanation(step))
            st.write("Tools used:", _step_tools(step))
            st.write("Why selected:", "This step is included because of your role, goals, detected data type, and data quality profile.")
            st.write("Output produced:", _step_output(step))
            st.write("History captured:", "User decision, action, tool, before/after dataset shape, affected columns, explanation, output, timestamp.")


def _actions_step() -> None:
    df = st.session_state.get("df_working")
    if not isinstance(df, pd.DataFrame):
        st.warning("Load data first.")
        return
    cleaning_tab, eda_tab, feature_tab, model_tab, nlp_tab = st.tabs(["Cleaning", "EDA", "Feature Engineering", "Machine Learning", "NLP"])
    with cleaning_tab:
        _cleaning_actions(df)
    with eda_tab:
        _eda_actions(st.session_state["df_working"])
    with feature_tab:
        _feature_actions(st.session_state["df_working"])
    with model_tab:
        _model_actions(st.session_state["df_working"])
    with nlp_tab:
        _nlp_actions(st.session_state["df_working"])


def _outputs_step() -> None:
    df = st.session_state.get("df_working")
    if not isinstance(df, pd.DataFrame):
        st.warning("Load data first.")
        return
    profile = profile_dataframe(df)
    actions = recommended_actions(df)
    report = html_report(df, profile, actions)
    st.subheader("Final Outputs")
    st.download_button("Download cleaned / working dataset CSV", df.to_csv(index=False), "cleaned_dataset.csv", "text/csv")
    st.download_button("Download HTML Report", report, "data-science-journey-report.html", "text/html")
    st.download_button("Download DOCX Report", docx_report(df, profile, actions), "data-science-journey-report.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    st.download_button("Download PDF Report", pdf_report_bytes(profile, actions), "data-science-journey-report.pdf", "application/pdf")
    if isinstance(st.session_state.get("model_results"), pd.DataFrame):
        st.download_button("Download model comparison CSV", st.session_state["model_results"].to_csv(index=False), "model_comparison.csv", "text/csv")
    render_journey_history()
    st.components.v1.html(report, height=520, scrolling=True)


def _cleaning_actions(df: pd.DataFrame) -> None:
    diagnostics = diagnostic_panel(df)
    st.subheader("Interactive Data Cleaning")
    st.write("The app will not clean blindly. Choose actions and confirm each operation.")
    if diagnostics["missing_values"]:
        strategy = st.selectbox("Missing values action", ["Fill with median", "Remove rows", "Fill with mean", "Fill with mode", "Fill with custom value", "Keep missing values"])
        custom = st.text_input("Custom missing value", value="Unknown") if strategy == "Fill with custom value" else ""
        st.caption("Recommended: median for numeric columns and mode/category handling for categorical columns because it preserves rows.")
        if st.button("Apply missing value decision"):
            before = df.copy()
            after = handle_missing(before, strategy, custom)
            st.session_state["df_working"] = after
            log_action("Data Cleaning - Missing Values", strategy, "Handled missing values", "Pandas fillna/dropna", before, after, "Missing values were treated based on the selected strategy.", f"Missing cells before: {int(before.isna().sum().sum())}; after: {int(after.isna().sum().sum())}")
            st.rerun()
    if diagnostics["duplicate_rows"]:
        if st.button("Remove duplicate rows"):
            before = df.copy()
            after = remove_duplicates(before)
            st.session_state["df_working"] = after
            log_action("Data Cleaning - Duplicates", "Remove duplicates", "Removed duplicate rows", "Pandas drop_duplicates", before, after, "Duplicates can inflate counts and bias model evaluation.", f"Removed {len(before) - len(after)} rows.")
            st.rerun()
    if diagnostics["empty_columns"]:
        if st.button("Drop empty columns"):
            before = df.copy()
            after = drop_empty_columns(before)
            st.session_state["df_working"] = after
            log_action("Data Cleaning - Empty Columns", "Drop empty columns", "Dropped all-null columns", "Pandas dropna(axis=1)", before, after, "Empty columns carry no analytical signal.", f"Dropped {before.shape[1] - after.shape[1]} columns.")
            st.rerun()
    if st.button("Standardize column names"):
        before = df.copy()
        after = standardize_column_names(before)
        st.session_state["df_working"] = after
        log_action("Data Cleaning - Column Names", "Standardize names", "Converted column names to snake_case", "Python regex + Pandas", before, after, "Standard names reduce downstream coding errors.", "Column names standardized.")
        st.rerun()
    date_cols = st.multiselect("Date columns to parse", diagnostics["date_columns"])
    if date_cols and st.button("Parse selected dates"):
        before = df.copy()
        after = parse_dates(before, date_cols)
        st.session_state["df_working"] = after
        log_action("Data Cleaning - Date Parsing", f"Parse {date_cols}", "Converted selected columns to datetime", "Pandas to_datetime", before, after, "Date parsing enables trends and date-based features.", f"Parsed {len(date_cols)} columns.")
        st.rerun()
    numeric_like = st.multiselect("Numeric-like text columns to convert", diagnostics["inconsistent_type_columns"])
    if numeric_like and st.button("Convert selected columns to numeric"):
        before = df.copy()
        after = convert_numeric_like(before, numeric_like)
        st.session_state["df_working"] = after
        log_action("Data Cleaning - Type Conversion", f"Convert {numeric_like}", "Converted numeric-like text to numeric", "Pandas to_numeric", before, after, "Correct numeric types enable statistics, charts, and modeling.", f"Converted {len(numeric_like)} columns.")
        st.rerun()
    outlier_strategy = st.selectbox("Outlier action", ["Keep outliers", "Cap outliers", "Remove outlier rows"])
    if st.button("Apply outlier decision"):
        before = df.copy()
        after = treat_outliers(before, outlier_strategy)
        st.session_state["df_working"] = after
        log_action("Data Cleaning - Outliers", outlier_strategy, "Applied outlier treatment", "IQR rule with Pandas", before, after, "Outliers were handled only after user confirmation.", f"Rows before: {len(before)}; rows after: {len(after)}")
        st.rerun()
    text_cols = st.multiselect("Text columns to normalize", diagnostics["text_columns"])
    if text_cols and st.button("Normalize selected text columns"):
        before = df.copy()
        after = normalize_text_columns(before, text_cols)
        st.session_state["df_working"] = after
        log_action("Data Cleaning - Text Normalization", f"Normalize {text_cols}", "Trimmed, lowercased, and normalized whitespace", "Pandas string methods", before, after, "Text normalization improves NLP consistency.", f"Normalized {len(text_cols)} text columns.")
        st.rerun()


def _eda_actions(df: pd.DataFrame) -> None:
    profile = profile_dataframe(df)
    st.subheader("Exploratory Data Analysis")
    st.dataframe(profile["numeric_summary"], use_container_width=True)
    st.dataframe(pd.DataFrame(business_insights(df)), use_container_width=True)
    st.dataframe(pd.DataFrame(chart_recommendations(df)), use_container_width=True)
    numeric = profile["numeric_columns"]
    categorical = profile["categorical_columns"]
    if numeric:
        selected = st.selectbox("Distribution column", numeric, key="journey_dist")
        st.plotly_chart(px.histogram(df, x=selected, marginal="box", title=f"Distribution of {selected}"), use_container_width=True)
    if categorical:
        selected_cat = st.selectbox("Categorical frequency column", categorical, key="journey_cat")
        counts = df[selected_cat].astype(str).value_counts().reset_index()
        counts.columns = [selected_cat, "count"]
        st.plotly_chart(px.bar(counts, x=selected_cat, y="count", title=f"Frequency of {selected_cat}"), use_container_width=True)
    if numeric and categorical:
        cat = st.selectbox("Group comparison category", categorical, key="journey_group_cat")
        num = st.selectbox("Group comparison metric", numeric, key="journey_group_num")
        grouped = df.groupby(cat, dropna=False)[num].mean().reset_index()
        st.plotly_chart(px.bar(grouped, x=cat, y=num, title=f"Average {num} by {cat}"), use_container_width=True)
    if st.button("Log EDA outputs"):
        log_action("Exploratory Data Analysis", "User reviewed EDA", "Generated real charts and summaries from current dataset", "Pandas + Plotly", df, df, "EDA selected charts based on numeric and categorical columns.", "Summary statistics, recommendations, and charts produced.")


def _feature_actions(df: pd.DataFrame) -> None:
    diagnostics = diagnostic_panel(df)
    ml_required = any(goal in st.session_state["goals"] for goal in ["Predict a numeric value", "Classify categories", "Build a machine learning model"])
    st.subheader("Feature Engineering")
    st.dataframe(feature_suggestions(df, diagnostics["date_columns"], diagnostics["text_columns"], ml_required), use_container_width=True)
    operations = st.multiselect(
        "Select feature engineering operations",
        ["Encode categorical variables", "Scale numerical features", "Create date-based features", "Create interaction features", "Create text features"],
    )
    text_col = None
    if "Create text features" in operations and diagnostics["text_columns"]:
        text_col = st.selectbox("Text column for TF-IDF features", diagnostics["text_columns"])
    if st.button("Apply feature engineering"):
        before = df.copy()
        after = before.copy()
        if "Create date-based features" in operations:
            after = create_date_features(after, diagnostics["date_columns"])
        if "Create text features" in operations and text_col:
            after = create_text_features(after, text_col)
        if "Create interaction features" in operations:
            after = create_interactions(after)
        if "Encode categorical variables" in operations:
            after = encode_categoricals(after)
        if "Scale numerical features" in operations:
            after = scale_numeric(after)
        st.session_state["feature_df"] = after
        st.session_state["df_working"] = after
        log_action("Feature Engineering", ", ".join(operations) or "No operation", "Created selected real feature outputs", "Pandas + scikit-learn preprocessing", before, after, "Feature engineering was applied only after user selection.", f"Columns before: {before.shape[1]}; after: {after.shape[1]}")
        st.rerun()


def _model_actions(df: pd.DataFrame) -> None:
    st.subheader("Machine Learning inside the journey")
    task = st.selectbox("What type of machine learning task do you want?", ["I am not sure - recommend based on my data", "Regression", "Classification", "Clustering", "Anomaly Detection"])
    target = None
    if task in {"I am not sure - recommend based on my data", "Regression", "Classification"}:
        target = st.selectbox("Target column", df.columns)
        inferred = "Regression" if task == "Regression" else "Classification" if task == "Classification" else None
        if inferred is None and target:
            from .ml_lab import infer_problem_type

            inferred = infer_problem_type(df[target])
        choices = model_options(inferred or "Classification")
        selected = st.multiselect("Select models to train", choices, default=choices[: min(4, len(choices))])
    if task in {"Regression", "Classification", "I am not sure - recommend based on my data"}:
        if st.button("Train and evaluate supervised models"):
            try:
                before = df.copy()
                problem_type, results = train_models(df, target, selected)
                st.session_state["model_problem_type"] = problem_type
                st.session_state["model_results"] = results
                st.success(f"Training complete. Inferred task: {problem_type}")
                st.dataframe(results, use_container_width=True)
                log_action("Model Training and Evaluation", f"Target: {target}; task: {task}", "Trained and evaluated real scikit-learn models", "scikit-learn Pipeline, train_test_split, metrics", before, before, "Models learned from train data and were evaluated on held-out test data.", f"{len(results)} model rows produced.")
            except Exception as exc:
                st.error(str(exc))
    if task in {"Clustering", "Anomaly Detection", "I am not sure - recommend based on my data"}:
        if st.button("Run clustering and anomaly detection"):
            try:
                summary = unsupervised_summary(df)
                st.dataframe(summary["cluster_profile"], use_container_width=True)
                st.plotly_chart(px.scatter(summary["projection"], x="pc1", y="pc2", color="cluster", symbol="isolation_forest"), use_container_width=True)
                log_action("Clustering and Anomaly Detection", task, "Generated clusters, PCA projection, and anomaly labels", "KMeans, DBSCAN, PCA, IsolationForest, LOF", df, df, "Unsupervised learning found patterns without a target column.", f"{len(summary['projection'])} records scored.")
            except Exception as exc:
                st.error(str(exc))
    if isinstance(st.session_state.get("model_results"), pd.DataFrame):
        st.subheader("Metric explanations")
        st.write("Accuracy: share of correct classifications. F1: balance between precision and recall. RMSE: typical regression error size. R2: variance explained by the model.")
        st.dataframe(st.session_state["model_results"], use_container_width=True)


def _nlp_actions(df: pd.DataFrame) -> None:
    diagnostics = diagnostic_panel(df)
    st.subheader("NLP Path")
    if not diagnostics["text_columns"]:
        st.info("No strong text column was detected. You can still select an object/category column if it contains text.")
    options = diagnostics["text_columns"] or list(df.select_dtypes(exclude="number").columns)
    if not options:
        st.warning("No text-like columns available.")
        return
    column = st.selectbox("Text column", options, key="journey_nlp_col")
    report = basic_nlp_report(df[column].fillna("").astype(str).tolist())
    st.metric("Documents", report["documents"])
    st.metric("Tokens", report["tokens"])
    st.dataframe(report["top_keywords"], use_container_width=True)
    if "tfidf_terms" in report:
        st.dataframe(report["tfidf_terms"], use_container_width=True)
    if st.button("Log NLP analysis"):
        log_action("NLP Analysis", f"Analyze {column}", "Ran tokenization, keyword extraction, Bag of Words, and TF-IDF", "Regex + scikit-learn text vectorizers", df, df, "Classical NLP was selected as an interpretable first pass.", f"{report['documents']} documents analyzed.")


def _set_data(df: pd.DataFrame, source_name: str, before: pd.DataFrame | None, source_type: str) -> None:
    st.session_state["df_original"] = df.copy()
    st.session_state["df_working"] = df.copy()
    st.session_state["source_name"] = source_name
    diagnostics = diagnostic_panel(df)
    st.session_state["diagnostics"] = diagnostics
    st.session_state["recommended_workflow"] = recommend_workflow(st.session_state["role"], st.session_state["goals"], diagnostics)
    log_action("Data Ingestion", source_type, "Loaded and inspected real data", "Pandas / source-specific loader", before, df, "The app loaded the selected data source and inferred structure from the actual records.", f"Loaded {df.shape[0]} rows and {df.shape[1]} columns from {source_name}.")
    st.success("Data loaded successfully.")


def _show_ingestion_summary(df: pd.DataFrame) -> None:
    diagnostics = diagnostic_panel(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Source", st.session_state.get("source_name") or "Loaded data")
    c2.metric("Rows", f"{len(df):,}")
    c3.metric("Columns", f"{df.shape[1]:,}")
    c4.metric("Detected type", diagnostics["dataset_type"])
    st.dataframe(df.head(50), use_container_width=True)
    st.dataframe(schema_table(df), use_container_width=True)


def _step_explanation(step: str) -> str:
    return {
        "Data Loading": "Load real user data and inspect shape, types, memory, and preview.",
        "Initial Assessment": "Detect quality issues, column roles, target candidates, text/date columns, and workflow fit.",
        "Data Cleaning": "Ask before missing-value, duplicate, outlier, type, date, text, and column-name operations.",
        "Exploratory Data Analysis": "Generate real summaries, distributions, group comparisons, correlations, and interpretation.",
        "Feature Engineering": "Create model-ready columns only when useful for the selected goal.",
        "Model Selection": "Choose supervised, clustering, or anomaly methods based on goal and data structure.",
        "Model Training": "Fit real models using train/test split and preprocessing pipelines.",
        "Model Evaluation": "Evaluate with task-appropriate metrics and explain trust limits.",
        "Prediction Interface": "Use trained outputs and model comparison to support prediction next steps.",
        "NLP Analysis": "Run text cleaning, tokens, Bag of Words, TF-IDF, and keyword extraction.",
        "Final Report": "Export dataset summary, decisions, outputs, lessons, and next steps.",
    }.get(step, "Perform the next professional data workflow operation.")


def _step_tools(step: str) -> str:
    return {
        "Data Loading": "Pandas, requests, sqlite3, pdfplumber, python-docx, Pillow",
        "Initial Assessment": "Pandas, NumPy",
        "Data Cleaning": "Pandas, regex",
        "Exploratory Data Analysis": "Pandas, Plotly",
        "Feature Engineering": "Pandas, scikit-learn preprocessing",
        "Model Selection": "scikit-learn",
        "Model Training": "scikit-learn Pipeline",
        "Model Evaluation": "scikit-learn metrics, Plotly",
        "Prediction Interface": "scikit-learn model outputs",
        "NLP Analysis": "Regex, CountVectorizer, TfidfVectorizer",
        "Final Report": "HTML, python-docx, lightweight PDF exporter",
    }.get(step, "Pandas and Streamlit")


def _step_output(step: str) -> str:
    return {
        "Data Loading": "Loaded dataframe and ingestion history entry.",
        "Initial Assessment": "Diagnostic panel and recommended workflow.",
        "Data Cleaning": "Cleaned dataframe with before/after audit trail.",
        "Exploratory Data Analysis": "Charts, summaries, and business interpretations.",
        "Feature Engineering": "Feature-engineered dataset.",
        "Model Selection": "Recommended model family and alternatives.",
        "Model Training": "Trained model comparison table.",
        "Model Evaluation": "Metrics and trust guidance.",
        "Prediction Interface": "Prediction-ready workflow artifact.",
        "NLP Analysis": "NLP metrics and term tables.",
        "Final Report": "Downloadable HTML, DOCX, PDF, CSV outputs.",
    }.get(step, "Documented output.")
