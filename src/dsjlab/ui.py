from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from .analytics import business_insights, chart_recommendations, health_score, kpi_candidates, schema_table
from .content import ANALYST_STEPS, CAREER_ROLES, INTERVIEW_TOPICS, SCIENTIST_STEPS, TOOL_COMPARISONS, learning_step
from .data_sources import list_samples, load_sample, load_uploaded, load_url
from .guided_journey import render_guided_journey, render_home, render_journey_history
from .history import latest_context
from .ml_lab import train_models, unsupervised_summary
from .nlp_lab import basic_nlp_report
from .profiling import clean_dataframe, profile_dataframe, recommended_actions
from .reports import docx_report, html_report, pdf_report_bytes
from .workflow_engine import build_workflow, deployment_checklist


def render_app() -> None:
    load_dotenv()
    st.set_page_config(page_title="Data Science Journey Lab", page_icon="DS", layout="wide")
    inject_style()
    st.sidebar.markdown("<div class='brand'>Data Science<br>Journey Lab</div>", unsafe_allow_html=True)
    st.sidebar.caption("AI-Powered Interactive Data Analyst & Data Scientist Simulator")
    pages = [
        "Home",
        "Guided Journey",
        "Journey History",
        "Data Analyst Journey",
        "Data Scientist Journey",
        "Machine Learning Lab",
        "Deep Learning Lab",
        "NLP Lab",
        "AI Mentor",
        "Interview Preparation Center",
        "Tool Comparison Center",
        "Career Development Center",
        "Professional Report Generator",
    ]
    default_page = st.session_state.get("app_page", "Home")
    module = st.sidebar.radio(
        "Workspace",
        pages,
        index=pages.index(default_page) if default_page in pages else 0,
    )
    st.session_state["app_page"] = module
    legacy_pages = {
        "Data Analyst Journey",
        "Data Scientist Journey",
        "Machine Learning Lab",
        "Deep Learning Lab",
        "NLP Lab",
        "AI Mentor",
        "Interview Preparation Center",
        "Tool Comparison Center",
        "Career Development Center",
        "Professional Report Generator",
    }
    df = dataset_panel() if module in legacy_pages else st.session_state.get("df_working", load_sample(list_samples()[0]))
    mentor_panel(module)
    if module == "Home":
        render_home()
    elif module == "Guided Journey":
        render_guided_journey()
    elif module == "Journey History":
        hero(module, df)
        render_journey_history()
    elif module == "Data Analyst Journey":
        hero(module, df)
        analyst_journey(df)
    elif module == "Data Scientist Journey":
        hero(module, df)
        scientist_journey(df)
    elif module == "Machine Learning Lab":
        hero(module, df)
        machine_learning_lab(df)
    elif module == "Deep Learning Lab":
        hero(module, df)
        deep_learning_lab()
    elif module == "NLP Lab":
        hero(module, df)
        nlp_lab(df)
    elif module == "AI Mentor":
        hero(module, df)
        ai_mentor()
    elif module == "Interview Preparation Center":
        hero(module, df)
        interview_center()
    elif module == "Tool Comparison Center":
        hero(module, df)
        tool_comparison_center()
    elif module == "Career Development Center":
        hero(module, df)
        career_center()
    else:
        hero(module, df)
        report_generator(df)


def inject_style() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #16202f;
            --muted: #64748b;
            --line: #d7dee8;
            --panel: #ffffff;
            --accent: #2563eb;
            --accent-2: #0f766e;
            --warn: #b45309;
        }
        .stApp { background: #f5f7fa; color: var(--ink); }
        section[data-testid="stSidebar"] { background: #111827; border-right: 1px solid #1f2937; }
        section[data-testid="stSidebar"] * { color: #f9fafb !important; }
        .brand { font-size: 1.35rem; font-weight: 800; line-height: 1.05; padding: .5rem 0 1rem 0; }
        .hero {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 20px 22px;
            margin: 4px 0 16px 0;
        }
        .hero h1 { margin: 0 0 6px 0; font-size: 1.75rem; letter-spacing: 0; }
        .hero p { margin: 0; color: var(--muted); }
        div[data-testid="stMetric"] {
            background: white;
            border: 1px solid var(--line);
            padding: 14px;
            border-radius: 8px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
        }
        .learning-card, .decision-card, .mentor-card {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 16px;
            margin: 10px 0;
        }
        .soft-panel {
            background: #eef6ff;
            border: 1px solid #bfdbfe;
            border-left: 4px solid var(--accent);
            padding: 14px;
            border-radius: 6px;
        }
        .risk-panel {
            background: #fff7ed;
            border: 1px solid #fed7aa;
            border-left: 4px solid var(--warn);
            padding: 14px;
            border-radius: 6px;
        }
        .small-label { color: var(--muted); font-size: .84rem; text-transform: uppercase; letter-spacing: 0; font-weight: 700; }
        .block-container { padding-top: 1.4rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(module: str, df: pd.DataFrame) -> None:
    score, risks = health_score(df)
    st.markdown(
        f"""
        <div class='hero'>
            <div class='small-label'>Professional workflow simulator</div>
            <h1>{module}</h1>
            <p>Performs the work, teaches the reasoning, explains tool choices, and turns outputs into portfolio-ready artifacts.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Data Health", f"{score}/100")
    c4.metric("Quality Signals", len(risks))


def dataset_panel() -> pd.DataFrame:
    st.sidebar.subheader("Data Source")
    source = st.sidebar.selectbox("Select source", ["Sample Dataset", "Upload File", "Website URL / API Endpoint"])
    if source == "Upload File":
        uploaded = st.sidebar.file_uploader("CSV, Excel, JSON, PDF, Word, image, SQLite", type=["csv", "xlsx", "xls", "json", "pdf", "docx", "png", "jpg", "jpeg", "webp", "db", "sqlite"])
        if uploaded:
            try:
                df = load_uploaded(uploaded)
                st.session_state["df"] = df
            except Exception as exc:
                st.sidebar.error(str(exc))
    elif source == "Website URL / API Endpoint":
        url = st.sidebar.text_input("CSV or JSON URL")
        if st.sidebar.button("Load URL") and url:
            try:
                st.session_state["df"] = load_url(url)
            except Exception as exc:
                st.sidebar.error(str(exc))
    else:
        sample = st.sidebar.selectbox("Built-in dataset", list_samples())
        st.session_state.setdefault("df", load_sample(sample))
        if st.sidebar.button("Load sample"):
            st.session_state["df"] = load_sample(sample)
    return st.session_state.get("df", load_sample(list_samples()[0]))


def mentor_panel(module: str) -> None:
    has_key = bool(os.getenv("OPENAI_API_KEY"))
    context = latest_context()
    with st.sidebar.expander("AI Mentor", expanded=True):
        st.write("Fallback educational mode is active." if not has_key else "AI key detected; local mentor guidance remains available.")
        st.write(f"Current focus: {module}")
        if context:
            st.write("Previous step:", context.get("step_name", "Not available"))
            st.write("Current evidence:", context.get("output", "Review latest output"))
            st.write("Next decision:", "Continue, clean, engineer features, model, or report based on the evidence.")
        st.write("Mentor prompt: What decision are we making, what evidence supports it, and what risk remains?")


def render_learning(step_name: str, index: int, steps: list[str], action: str = "analysis") -> None:
    step = learning_step(step_name, index, steps, action)
    st.progress((index + 1) / len(steps), text=f"Step {index + 1} of {len(steps)}")
    st.markdown(f"<div class='learning-card'><h3>{step.name}</h3></div>", unsafe_allow_html=True)
    left, middle, right = st.columns(3)
    left.info(step.previous)
    middle.success(step.current)
    right.warning(step.next_step)
    with st.expander("Learning layer"):
        st.write("Why this step matters:", step.why)
        st.write("Common mistakes:", ", ".join(step.mistakes))
        st.write("Best practice:", step.best_practice)
        st.write("Real company perspective:", step.company_perspective)
        st.write("Alternative approaches:", ", ".join(step.alternatives))
        st.write("Expected output:", step.expected_output)
    with st.expander("Tool decision explanation"):
        decision = step.tool_decision
        st.write("Selected tool:", decision.selected_tool)
        st.write("Reason:", decision.reason)
        st.write("Advantages:", ", ".join(decision.advantages))
        st.write("Limitations:", ", ".join(decision.limitations))
        st.write("Alternatives:", ", ".join(decision.alternatives))
        st.write("Enterprise alternatives:", ", ".join(decision.enterprise_alternatives))
        st.write("Company perspective:", decision.company_perspective)


def analyst_journey(df: pd.DataFrame) -> None:
    step_name = st.selectbox("Workflow step", ANALYST_STEPS)
    workflow = build_workflow("analyst", step_name)
    render_learning(step_name, workflow.index, ANALYST_STEPS)
    profile = profile_dataframe(df)
    overview, quality, eda, insights_tab, dashboard = st.tabs(["Overview", "Quality", "EDA", "Insights", "Dashboard"])
    with overview:
        st.subheader("Data Understanding")
        st.dataframe(schema_table(df), use_container_width=True)
        st.subheader("Preview")
        st.dataframe(df.head(100), use_container_width=True)
    with quality:
        st.subheader("Interactive Decision Guide")
        st.dataframe(pd.DataFrame(recommended_actions(df)), use_container_width=True)
        score, risks = health_score(df)
        st.markdown("<div class='risk-panel'><strong>Risk review</strong><br>" + "<br>".join(risks) + "</div>", unsafe_allow_html=True)
    with eda:
        numeric = profile["numeric_columns"]
        categorical = profile["categorical_columns"]
        if numeric:
            col = st.selectbox("Visualize numeric column", numeric)
            st.plotly_chart(px.histogram(df, x=col, marginal="box", title=f"Distribution of {col}"), use_container_width=True)
            if len(numeric) >= 2:
                x_col = st.selectbox("Scatter X", numeric, index=0)
                y_col = st.selectbox("Scatter Y", numeric, index=1)
                st.plotly_chart(px.scatter(df, x=x_col, y=y_col, color=categorical[0] if categorical else None, title=f"{x_col} vs {y_col}"), use_container_width=True)
            st.subheader("Correlation Matrix")
            st.dataframe(profile["correlation_matrix"], use_container_width=True)
        else:
            st.info("No numeric columns found for statistical EDA.")
    with insights_tab:
        st.subheader("Business Insights")
        st.dataframe(pd.DataFrame(business_insights(df)), use_container_width=True)
        st.subheader("KPI Discovery")
        st.dataframe(kpi_candidates(df), use_container_width=True)
        st.subheader("Chart Recommendations")
        st.dataframe(pd.DataFrame(chart_recommendations(df)), use_container_width=True)
    with dashboard:
        numeric = profile["numeric_columns"]
        categorical = profile["categorical_columns"]
        if numeric and categorical:
            cat = st.selectbox("Dashboard dimension", categorical)
            metric = st.selectbox("Dashboard metric", numeric, key="dashboard_metric")
            agg = st.selectbox("Aggregation", ["mean", "sum", "median", "count"])
            grouped = getattr(df.groupby(cat, dropna=False)[metric], agg)().reset_index()
            st.plotly_chart(px.bar(grouped, x=cat, y=metric, title=f"{agg.title()} {metric} by {cat}"), use_container_width=True)
        else:
            st.info("Dashboard builder needs at least one numeric and one categorical column.")


def scientist_journey(df: pd.DataFrame) -> None:
    step_name = st.selectbox("Workflow step", SCIENTIST_STEPS)
    workflow = build_workflow("scientist", step_name, action="modeling")
    render_learning(step_name, workflow.index, SCIENTIST_STEPS, action="modeling")
    prep, modeling, explain, deploy = st.tabs(["Readiness", "Modeling", "Explainability", "Deployment"])
    with prep:
        st.subheader("Modeling Readiness")
        st.dataframe(schema_table(df), use_container_width=True)
        st.dataframe(profile_dataframe(df)["numeric_summary"], use_container_width=True)
    with modeling:
        target = st.selectbox("Select target column", df.columns)
        if st.button("Run guided model comparison"):
            try:
                problem_type, results = train_models(clean_dataframe(df), target)
                st.success(f"Inferred problem type: {problem_type}")
                st.dataframe(results, use_container_width=True)
            except Exception as exc:
                st.error(str(exc))
    with explain:
        st.markdown(
            "<div class='soft-panel'>Explainability checklist: compare feature effects, inspect errors by segment, document metric tradeoffs, and translate model behavior into stakeholder language.</div>",
            unsafe_allow_html=True,
        )
    with deploy:
        st.dataframe(pd.DataFrame(deployment_checklist()), use_container_width=True)


def machine_learning_lab(df: pd.DataFrame) -> None:
    supervised, unsupervised, guidance = st.tabs(["Supervised", "Unsupervised", "Model Guide"])
    with supervised:
        st.write("Run classical ML baselines and compare model families with professional metric explanations.")
        target = st.selectbox("Target column", df.columns, key="ml_target")
        if st.button("Train ML baselines"):
            try:
                problem_type, results = train_models(clean_dataframe(df), target)
                st.info(f"Selected workflow: {problem_type}")
                st.dataframe(results, use_container_width=True)
                metric = "RMSE" if problem_type == "Regression" else "F1"
                if metric in results:
                    st.plotly_chart(px.bar(results, x="model", y=metric, color="status", title=f"Model comparison by {metric}"), use_container_width=True)
            except Exception as exc:
                st.error(str(exc))
    with unsupervised:
        if st.button("Run clustering, PCA, and anomaly detection"):
            try:
                summary = unsupervised_summary(clean_dataframe(df))
                st.dataframe(summary["cluster_profile"], use_container_width=True)
                st.plotly_chart(px.scatter(summary["projection"], x="pc1", y="pc2", color="cluster", symbol="isolation_forest", title="PCA projection with cluster and anomaly signals"), use_container_width=True)
            except Exception as exc:
                st.error(str(exc))
    with guidance:
        st.dataframe(
            pd.DataFrame(
                [
                    ["Regression", "Continuous target", "MAE/RMSE/R2", "Use when predicting amounts, prices, time, demand."],
                    ["Classification", "Category target", "F1/Accuracy/Recall/Precision", "Use when predicting churn, fraud, conversion, risk."],
                    ["Clustering", "No target", "Silhouette/profile review", "Use for segmentation and pattern discovery."],
                    ["Anomaly Detection", "Rare unusual behavior", "Investigation precision", "Use for fraud, errors, monitoring, unusual operations."],
                ],
                columns=["Family", "Signal", "Metric", "Professional use"],
            ),
            use_container_width=True,
        )


def deep_learning_lab() -> None:
    st.write("Deep learning lab explains architectures, framework selection, training risks, and production readiness without forcing heavy local GPU dependencies.")
    frameworks = pd.DataFrame(
        [
            ["Dense Neural Network", "Structured numeric/tabular baselines", "Keras or PyTorch"],
            ["CNN", "Images, spatial patterns, visual inspection", "TensorFlow/Keras or PyTorch"],
            ["RNN/LSTM/GRU", "Sequences and time-series learning", "Keras or PyTorch"],
            ["Autoencoder", "Compression, anomaly detection, representation learning", "PyTorch"],
            ["Transfer Learning", "Small image/text datasets with pretrained models", "Hugging Face, KerasCV, torchvision"],
        ],
        columns=["Architecture", "Use case", "Recommended framework"],
    )
    st.dataframe(frameworks, use_container_width=True)
    st.subheader("Training Decision Simulator")
    task = st.selectbox("Task type", ["Tabular prediction", "Image classification", "Text classification", "Time-series forecasting", "Anomaly detection"])
    guidance = {
        "Tabular prediction": "Start with scikit-learn or XGBoost. Use neural networks only when interactions are complex and data volume is high.",
        "Image classification": "Use transfer learning with a pretrained CNN or vision transformer before training from scratch.",
        "Text classification": "Start with TF-IDF baselines, then compare a Hugging Face transformer if business value justifies latency and cost.",
        "Time-series forecasting": "Establish naive and statistical baselines before LSTM/GRU models.",
        "Anomaly detection": "Autoencoders can work, but compare Isolation Forest and domain rules first.",
    }
    st.info(guidance[task])
    render_learning("Framework Selection", 0, ["Framework Selection", "Architecture Design", "Training", "Evaluation", "Deployment Readiness"], "modeling")


def nlp_lab(df: pd.DataFrame) -> None:
    text_columns = list(df.select_dtypes(exclude="number").columns)
    if not text_columns:
        st.warning("Load a dataset with text columns to run NLP analysis.")
        return
    column = st.selectbox("Text column", text_columns)
    report = basic_nlp_report(df[column].astype(str).tolist())
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", report["documents"])
    c2.metric("Tokens", report["tokens"])
    c3.metric("Unique Terms", report["unique_terms"])
    st.subheader("Tokenization and Keyword Extraction")
    st.dataframe(report["top_keywords"], use_container_width=True)
    if "tfidf_terms" in report:
        st.subheader("TF-IDF")
        st.dataframe(report["tfidf_terms"], use_container_width=True)
    render_learning("Complete NLP Pipeline", 0, ["Text Loading", "Cleaning", "Tokenization", "Feature Extraction", "Modeling", "Evaluation"], "analysis")


def ai_mentor() -> None:
    question = st.text_area("Ask the mentor")
    if st.button("Get mentor guidance"):
        st.markdown(
            "<div class='soft-panel'>Start by naming the business decision, then identify the evidence needed, the tool that fits the data, and the risk of being wrong. In an interview, explain both the technical choice and the stakeholder impact.</div>",
            unsafe_allow_html=True,
        )
        if question:
            st.write("Your question:", question)


def interview_center() -> None:
    topic = st.selectbox("Topic", list(INTERVIEW_TOPICS))
    item = INTERVIEW_TOPICS[topic]
    st.subheader(topic)
    st.write("Data Analyst question:", item["analyst"])
    st.write("Data Scientist question:", item["scientist"])
    st.success(item["answer"])


def tool_comparison_center() -> None:
    rows = [
        {"Tool A": a, "Tool B": b, "Strengths / Decision guidance": guidance, "Weakness / Risk": "Wrong choice increases cost, latency, complexity, or maintenance.", "Industry adoption": "Common in professional teams"}
        for a, b, guidance in TOOL_COMPARISONS
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


def career_center() -> None:
    roles = pd.DataFrame(CAREER_ROLES, columns=["Role", "Professional focus"])
    st.dataframe(roles, use_container_width=True)
    st.markdown(
        "<div class='soft-panel'>Portfolio advice: describe this project as an end-to-end analytics simulator, not just a dashboard. Highlight data ingestion, workflow education, ML baselines, NLP, report generation, and tool-decision reasoning.</div>",
        unsafe_allow_html=True,
    )


def report_generator(df: pd.DataFrame) -> None:
    profile = profile_dataframe(df)
    actions = recommended_actions(df)
    report = html_report(df, profile, actions)
    st.download_button("Download HTML Report", report, "data-science-journey-report.html", "text/html")
    try:
        st.download_button("Download DOCX Report", docx_report(df, profile, actions), "data-science-journey-report.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    except RuntimeError as exc:
        st.info(str(exc))
    st.download_button("Download PDF Report", pdf_report_bytes(profile, actions), "data-science-journey-report.pdf", "application/pdf")
    st.subheader("Report Preview")
    st.components.v1.html(report, height=600, scrolling=True)
