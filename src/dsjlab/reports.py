from __future__ import annotations

from datetime import datetime
from html import escape
from io import BytesIO

import pandas as pd

from .analytics import business_insights, kpi_candidates, schema_table
from .content import CAREER_ROLES, TOOL_COMPARISONS


def html_report(df: pd.DataFrame, profile: dict[str, object], actions: list[dict[str, str]], title: str = "Data Science Journey Lab Report") -> str:
    action_rows = "".join(
        f"<tr><td>{escape(a['issue'])}</td><td>{escape(a['recommendation'])}</td><td>{escape(a['why'])}</td></tr>"
        for a in actions
    )
    insight_rows = "".join(
        f"<tr><td>{escape(i['finding'])}</td><td>{escape(i['why_it_matters'])}</td><td>{escape(i['next_action'])}</td></tr>"
        for i in business_insights(df)
    )
    tool_rows = "".join(f"<tr><td>{escape(a)}</td><td>{escape(b)}</td><td>{escape(c)}</td></tr>" for a, b, c in TOOL_COMPARISONS[:6])
    career_rows = "".join(f"<tr><td>{escape(role)}</td><td>{escape(focus)}</td></tr>" for role, focus in CAREER_ROLES)
    kpis = kpi_candidates(df)
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{escape(title)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 40px; color: #172033; }}
    h1, h2 {{ color: #102a43; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
    th, td {{ border: 1px solid #d9e2ec; padding: 8px; text-align: left; }}
    th {{ background: #f0f4f8; }}
    .metric {{ display: inline-block; margin-right: 24px; padding: 12px; background: #f8fafc; border: 1px solid #d9e2ec; }}
    .note {{ background: #eef6ff; border-left: 4px solid #2563eb; padding: 12px; margin: 12px 0; }}
  </style>
</head>
<body>
  <h1>{escape(title)}</h1>
  <p>Generated {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>
  <h2>Dataset Overview</h2>
  <div class="metric">Rows: {profile.get("rows")}</div>
  <div class="metric">Columns: {profile.get("columns")}</div>
  <div class="metric">Memory MB: {profile.get("memory_mb")}</div>
  <h2>Quality Recommendations</h2>
  <table><tr><th>Issue</th><th>Recommendation</th><th>Reason</th></tr>{action_rows}</table>
  <h2>Schema</h2>
  {schema_table(df).to_html(index=False)}
  <h2>KPI Discovery</h2>
  {(kpis if not kpis.empty else pd.DataFrame([{"note": "No numeric KPI candidates detected."}])).to_html(index=False)}
  <h2>Business Insights</h2>
  <table><tr><th>Finding</th><th>Why It Matters</th><th>Next Action</th></tr>{insight_rows}</table>
  <h2>Tool Selection Reasoning</h2>
  <table><tr><th>Tool A</th><th>Tool B</th><th>Decision Guidance</th></tr>{tool_rows}</table>
  <h2>Interview Notes</h2>
  <div class="note">Be ready to explain missing values, outliers, metric selection, leakage prevention, explainability, and business tradeoffs.</div>
  <h2>Career Mapping</h2>
  <table><tr><th>Role</th><th>How This Workflow Maps</th></tr>{career_rows}</table>
  <h2>Preview</h2>
  {df.head(25).to_html(index=False)}
  <h2>Lessons Learned</h2>
  <p>This report documents profiling, data quality checks, EDA, KPI reasoning, model-readiness thinking, tool selection, career mapping, and next recommendations.</p>
</body>
</html>"""


def docx_report(df: pd.DataFrame, profile: dict[str, object], actions: list[dict[str, str]]) -> bytes:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("python-docx is required for DOCX export.") from exc
    document = Document()
    document.add_heading("Data Science Journey Lab Report", level=1)
    document.add_paragraph(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    document.add_heading("Dataset Overview", level=2)
    document.add_paragraph(f"Rows: {profile.get('rows')} | Columns: {profile.get('columns')} | Memory MB: {profile.get('memory_mb')}")
    document.add_heading("Quality Recommendations", level=2)
    table = document.add_table(rows=1, cols=3)
    table.rows[0].cells[0].text = "Issue"
    table.rows[0].cells[1].text = "Recommendation"
    table.rows[0].cells[2].text = "Reason"
    for action in actions:
        row = table.add_row().cells
        row[0].text = action["issue"]
        row[1].text = action["recommendation"]
        row[2].text = action["why"]
    document.add_heading("Business Insights", level=2)
    for insight in business_insights(df):
        document.add_paragraph(f"{insight['finding']} {insight['next_action']}", style=None)
    document.add_heading("Career Mapping", level=2)
    for role, focus in CAREER_ROLES:
        document.add_paragraph(f"{role}: {focus}")
    document.add_heading("Dataset Preview", level=2)
    preview = document.add_table(rows=1, cols=len(df.head().columns))
    for index, column in enumerate(df.head().columns):
        preview.rows[0].cells[index].text = str(column)
    for _, data_row in df.head(10).iterrows():
        cells = preview.add_row().cells
        for index, value in enumerate(data_row):
            cells[index].text = str(value)
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def pdf_report_bytes(profile: dict[str, object], actions: list[dict[str, str]]) -> bytes:
    lines = [
        "Data Science Journey Lab Report",
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Rows: {profile.get('rows')}  Columns: {profile.get('columns')}  Memory MB: {profile.get('memory_mb')}",
        "Recommendations:",
    ]
    lines.extend(f"- {action['issue']}: {action['recommendation']}" for action in actions)
    text = " | ".join(lines).replace("\\", "/").replace("(", "[").replace(")", "]")
    stream = f"BT /F1 12 Tf 50 760 Td ({text[:1800]}) Tj ET"
    objects = [
        "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj",
        "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj",
        "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj",
        "4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj",
        f"5 0 obj << /Length {len(stream)} >> stream\n{stream}\nendstream endobj",
    ]
    body = "%PDF-1.4\n" + "\n".join(objects) + "\n"
    xref_start = len(body.encode("latin-1"))
    body += "xref\n0 6\n0000000000 65535 f \n"
    offset = len("%PDF-1.4\n".encode("latin-1"))
    for obj in objects:
        body += f"{offset:010d} 00000 n \n"
        offset += len((obj + "\n").encode("latin-1"))
    body += f"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF"
    return body.encode("latin-1", errors="ignore")
