import pandas as pd

from src.dsjlab.ml_lab import infer_problem_type
from src.dsjlab.analytics import business_insights, health_score, kpi_candidates, schema_table
from src.dsjlab.ml_lab import unsupervised_summary
from src.dsjlab.nlp_lab import basic_nlp_report
from src.dsjlab.profiling import clean_dataframe, profile_dataframe, recommended_actions
from src.dsjlab.reports import html_report, pdf_report_bytes


def test_profile_and_clean_dataframe():
    df = pd.DataFrame({"age": [20, None, 40], "segment": ["A", None, "B"]})
    profile = profile_dataframe(df)
    actions = recommended_actions(df)
    cleaned = clean_dataframe(df)
    assert profile["rows"] == 3
    assert len(actions) == 2
    assert cleaned.isna().sum().sum() == 0


def test_analytics_engine():
    df = pd.DataFrame({"segment": ["A", "A", "B"], "revenue": [10, 20, 90], "cost": [5, 8, 70]})
    score, risks = health_score(df)
    assert 0 <= score <= 100
    assert risks
    assert len(schema_table(df)) == 3
    assert not kpi_candidates(df).empty
    assert business_insights(df)


def test_problem_type_inference():
    assert infer_problem_type(pd.Series([0, 1, 1, 0])) == "Classification"
    assert infer_problem_type(pd.Series(range(20))) == "Regression"


def test_nlp_report():
    report = basic_nlp_report(["Data science is useful", "Science teams use data"])
    assert report["documents"] == 2
    assert report["tokens"] > 0
    assert "top_keywords" in report


def test_reports_generate_bytes():
    df = pd.DataFrame({"x": [1, 2]})
    profile = profile_dataframe(df)
    actions = recommended_actions(df)
    assert "Data Science Journey Lab Report" in html_report(df, profile, actions)
    assert pdf_report_bytes(profile, actions).startswith(b"%PDF")


def test_unsupervised_summary():
    df = pd.DataFrame({"x": [1, 2, 3, 10, 11, 12], "y": [1, 1, 2, 10, 11, 12]})
    summary = unsupervised_summary(df)
    assert {"projection", "cluster_profile"} <= set(summary)
    assert len(summary["projection"]) == len(df)
