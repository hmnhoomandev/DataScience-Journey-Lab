from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolDecision:
    selected_tool: str
    reason: str
    advantages: list[str]
    limitations: list[str]
    alternatives: list[str]
    enterprise_alternatives: list[str]
    company_perspective: str


@dataclass(frozen=True)
class LearningStep:
    name: str
    previous: str
    current: str
    next_step: str
    why: str
    mistakes: list[str]
    best_practice: str
    company_perspective: str
    tool_decision: ToolDecision
    alternatives: list[str]
    expected_output: str


def decision_for(dataset_type: str, action: str) -> ToolDecision:
    if dataset_type == "text":
        return ToolDecision(
            selected_tool="Pandas + scikit-learn text utilities",
            reason="They are dependable for first-pass NLP workflows, feature extraction, and supervised baselines.",
            advantages=["Fast iteration", "Easy inspection", "Strong baseline modeling support"],
            limitations=["Limited deep language understanding", "Needs careful preprocessing"],
            alternatives=["spaCy", "NLTK", "Hugging Face Transformers"],
            enterprise_alternatives=["Vertex AI", "Azure AI Language", "Databricks Mosaic AI"],
            company_perspective="Teams usually start with interpretable baselines before paying the cost of transformer models.",
        )
    if action == "modeling":
        return ToolDecision(
            selected_tool="scikit-learn",
            reason="It provides production-proven classical ML models with consistent APIs and strong educational clarity.",
            advantages=["Consistent estimator API", "Good metrics", "Fast baselines", "Easy cross-validation"],
            limitations=["Not ideal for deep learning", "Large-scale distributed training needs other platforms"],
            alternatives=["XGBoost", "LightGBM", "CatBoost", "PyTorch", "TensorFlow"],
            enterprise_alternatives=["SageMaker", "Databricks ML", "Vertex AI", "Azure ML"],
            company_perspective="Most teams establish scikit-learn baselines before introducing heavier infrastructure.",
        )
    return ToolDecision(
        selected_tool="Pandas",
        reason="The selected data is structured and small-to-medium sized, where Pandas is the industry default.",
        advantages=["Readable transformations", "Rich ecosystem", "Excellent exploratory workflow"],
        limitations=["Memory-bound on large data", "Single-machine processing"],
        alternatives=["Polars", "DuckDB", "Dask", "PySpark"],
        enterprise_alternatives=["Snowflake", "BigQuery", "Databricks", "Redshift"],
        company_perspective="Startups often analyze extracts in Pandas; enterprises usually move governed workloads into warehouses.",
    )


ANALYST_STEPS = [
    "Data Source Selection",
    "Data Understanding",
    "Data Profiling",
    "Data Quality Assessment",
    "Missing Value Analysis",
    "Duplicate Analysis",
    "Outlier Detection",
    "Data Cleaning",
    "Data Transformation",
    "Exploratory Data Analysis",
    "Visualization",
    "Business Insights",
    "KPI Discovery",
    "Dashboard Creation",
    "Final Report",
]

SCIENTIST_STEPS = [
    "Problem Definition",
    "Goal Selection",
    "Target Selection",
    "Data Preparation",
    "Train/Test Split",
    "Feature Engineering",
    "Feature Selection",
    "Model Selection",
    "Model Training",
    "Model Evaluation",
    "Model Comparison",
    "Explainability",
    "Prediction Interface",
    "Deployment Readiness Check",
    "Final Data Science Report",
]


def learning_step(name: str, index: int, steps: list[str], action: str = "analysis") -> LearningStep:
    previous = "This is the first step; the work begins by setting context." if index == 0 else steps[index - 1]
    next_step = "This workflow ends with a professional artifact and recommendations." if index == len(steps) - 1 else steps[index + 1]
    return LearningStep(
        name=name,
        previous=f"Previous step: {previous}. Review what was produced and confirm it is trustworthy enough to build on.",
        current=f"Current step: {name}. The platform performs the task and explains the professional reasoning behind it.",
        next_step=f"Next step: {next_step}. The output here becomes input for that decision.",
        why=f"{name} matters because professional analytics work is a chain of decisions, not a pile of charts.",
        mistakes=[
            "Skipping assumptions because the result looks plausible.",
            "Using a tool because it is familiar instead of because it fits the data and goal.",
            "Failing to document decisions for stakeholders or future teammates.",
        ],
        best_practice="Document the decision, validate the output, and keep the workflow reproducible.",
        company_perspective="In companies, this step is judged by whether it reduces uncertainty and supports a business decision.",
        tool_decision=decision_for("tabular", action),
        alternatives=["Manual spreadsheet review", "SQL-first analysis", "Warehouse-native BI tools", "Notebook workflow"],
        expected_output=f"A clear {name.lower()} artifact with findings, risks, and recommended next actions.",
    )


INTERVIEW_TOPICS = {
    "Missing Values": {
        "analyst": "How do missing values affect KPI reporting?",
        "scientist": "How can missing data introduce model bias?",
        "answer": "Missing values can distort distributions, reduce sample size, and create biased conclusions. A strong answer explains the pattern of missingness, compares imputation options, and validates the impact after treatment.",
    },
    "Outliers": {
        "analyst": "When should an outlier be removed from a business analysis?",
        "scientist": "How do outliers affect linear models and tree models differently?",
        "answer": "Outliers should be investigated before removal. They may be data errors, rare but valid events, or high-value business signals. Treatment depends on domain context and model sensitivity.",
    },
    "Model Evaluation": {
        "analyst": "How do you explain model performance to non-technical stakeholders?",
        "scientist": "Why is accuracy sometimes a poor metric?",
        "answer": "Evaluation must match the business cost of mistakes. Accuracy can hide minority-class failures, so precision, recall, F1, ROC-AUC, MAE, RMSE, or business KPIs may be more appropriate.",
    },
    "EDA": {
        "analyst": "How do you move from exploratory charts to business recommendations?",
        "scientist": "How can EDA create data leakage risk?",
        "answer": "Strong EDA separates observation from recommendation. For modeling, avoid using target-derived information or future data when creating features.",
    },
    "Feature Engineering": {
        "analyst": "Why do analysts create derived metrics?",
        "scientist": "What makes a feature useful for prediction?",
        "answer": "Derived metrics encode business logic and improve signal quality. A useful feature is available at prediction time, stable, interpretable enough for the use case, and improves validation performance.",
    },
    "Explainability": {
        "analyst": "How do you explain a model-driven recommendation to leadership?",
        "scientist": "What are the limits of feature importance?",
        "answer": "Explainability should connect model behavior to stakeholder decisions. Feature importance can be unstable or correlation-driven, so it should be checked with error analysis and domain review.",
    },
}


TOOL_COMPARISONS = [
    ("Pandas", "Polars", "Pandas is mature and familiar; Polars is faster for many columnar workloads."),
    ("Pandas", "DuckDB", "Pandas is flexible in memory; DuckDB is excellent for SQL analytics over files."),
    ("scikit-learn", "TensorFlow", "scikit-learn is ideal for classical ML; TensorFlow targets neural networks and deployment."),
    ("TensorFlow", "PyTorch", "TensorFlow has mature deployment tooling; PyTorch is favored for research ergonomics."),
    ("CNN", "Transformers", "CNNs are strong for local spatial patterns; transformers are powerful when context and scale matter."),
    ("Random Forest", "XGBoost", "Random Forest is robust and simple; XGBoost often wins structured prediction benchmarks."),
    ("SQLite", "PostgreSQL", "SQLite is lightweight and local; PostgreSQL is multi-user and production-grade."),
    ("FAISS", "ChromaDB", "FAISS is a fast vector index; ChromaDB adds developer-friendly vector database features."),
]


CAREER_ROLES = [
    ("Data Analyst", "KPI analysis, dashboards, data quality review, business recommendations"),
    ("BI Analyst", "Semantic models, recurring reports, stakeholder metric definitions"),
    ("Analytics Engineer", "SQL transformation layers, tested data marts, data contracts"),
    ("Data Scientist", "Predictive modeling, experiments, causal reasoning, model evaluation"),
    ("Machine Learning Engineer", "Training pipelines, serving, monitoring, model reliability"),
    ("AI Engineer", "LLM workflows, retrieval, evaluation, safety, product integration"),
    ("Data Engineer", "Pipelines, orchestration, storage, performance, data reliability"),
]
