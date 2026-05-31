from __future__ import annotations

import io
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests


SAMPLE_DIR = Path("sample_data")


def ensure_sample_data() -> None:
    SAMPLE_DIR.mkdir(exist_ok=True)
    customer = SAMPLE_DIR / "customer_churn.csv"
    sales = SAMPLE_DIR / "retail_sales.csv"
    if not customer.exists():
        customer.write_text(
            "customer_id,age,tenure_months,monthly_spend,support_tickets,contract,churn\n"
            "1,22,3,29.9,4,monthly,1\n"
            "2,41,26,82.5,1,annual,0\n"
            "3,35,14,54.0,2,monthly,0\n"
            "4,67,5,39.5,5,monthly,1\n"
            "5,29,33,95.2,0,annual,0\n"
            "6,,8,45.0,3,monthly,1\n"
            "7,52,48,120.0,1,annual,0\n"
            "8,31,10,58.4,2,monthly,0\n",
            encoding="utf-8",
        )
    if not sales.exists():
        sales.write_text(
            "order_id,region,category,revenue,cost,units,order_date\n"
            "1001,North,Software,1200,420,3,2026-01-05\n"
            "1002,West,Hardware,850,510,2,2026-01-06\n"
            "1003,South,Services,2400,900,4,2026-01-11\n"
            "1004,East,Software,1600,520,4,2026-02-01\n"
            "1005,North,Services,1900,700,3,2026-02-15\n"
            "1006,West,Software,700,250,1,2026-03-02\n",
            encoding="utf-8",
        )


def list_samples() -> list[str]:
    ensure_sample_data()
    return sorted(path.name for path in SAMPLE_DIR.glob("*.csv"))


def load_sample(name: str) -> pd.DataFrame:
    ensure_sample_data()
    return pd.read_csv(SAMPLE_DIR / name)


def load_uploaded(uploaded_file: Any) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    if name.endswith(".json"):
        return pd.read_json(uploaded_file)
    if name.endswith(".pdf"):
        return _pdf_to_frame(uploaded_file)
    if name.endswith(".docx"):
        return _docx_to_frame(uploaded_file)
    if name.endswith((".png", ".jpg", ".jpeg", ".webp")):
        return _image_to_frame(uploaded_file)
    if name.endswith(".db") or name.endswith(".sqlite"):
        with tempfile.NamedTemporaryFile(suffix=".sqlite") as handle:
            handle.write(uploaded_file.getvalue())
            handle.flush()
            connection = sqlite3.connect(handle.name)
            tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", connection)
            if tables.empty:
                raise ValueError("SQLite database does not contain tables.")
            return pd.read_sql(f"SELECT * FROM {tables.iloc[0, 0]}", connection)
    raise ValueError("Supported uploads: CSV, Excel, JSON, PDF, DOCX, images, and SQLite.")


def load_url(url: str) -> pd.DataFrame:
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    content_type = response.headers.get("content-type", "")
    if "json" in content_type or url.lower().endswith(".json"):
        return pd.read_json(io.StringIO(response.text))
    return pd.read_csv(io.StringIO(response.text))


def _pdf_to_frame(uploaded_file: Any) -> pd.DataFrame:
    try:
        import pdfplumber
    except ImportError as exc:
        raise ValueError("Install pdfplumber to process PDF files.") from exc
    rows = []
    with pdfplumber.open(io.BytesIO(uploaded_file.getvalue())) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            rows.append({"page": page_number, "text": text})
    return pd.DataFrame(rows)


def _docx_to_frame(uploaded_file: Any) -> pd.DataFrame:
    try:
        from docx import Document
    except ImportError as exc:
        raise ValueError("Install python-docx to process Word files.") from exc
    document = Document(io.BytesIO(uploaded_file.getvalue()))
    return pd.DataFrame({"paragraph": range(1, len(document.paragraphs) + 1), "text": [p.text for p in document.paragraphs]})


def _image_to_frame(uploaded_file: Any) -> pd.DataFrame:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Install Pillow to process images.") from exc
    image = Image.open(io.BytesIO(uploaded_file.getvalue()))
    return pd.DataFrame(
        [
            {
                "file_name": uploaded_file.name,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "format": image.format,
                "analysis_note": "Image metadata loaded. Add OCR or computer vision extensions for pixel-level analysis.",
            }
        ]
    )
