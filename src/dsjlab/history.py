from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st


def init_history() -> None:
    st.session_state.setdefault("journey_history", [])


def log_action(
    step_name: str,
    user_decision: str,
    action_performed: str,
    tool_used: str,
    before_df: pd.DataFrame | None,
    after_df: pd.DataFrame | None,
    explanation: str,
    output: str,
) -> None:
    init_history()
    st.session_state["journey_history"].append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "step_name": step_name,
            "user_decision": user_decision,
            "action_performed": action_performed,
            "tool_used": tool_used,
            "dataset_before": _shape(before_df),
            "dataset_after": _shape(after_df),
            "columns_before": list(before_df.columns) if before_df is not None else [],
            "columns_after": list(after_df.columns) if after_df is not None else [],
            "explanation": explanation,
            "output": output,
        }
    )


def history_dataframe() -> pd.DataFrame:
    init_history()
    return pd.DataFrame(st.session_state["journey_history"])


def clear_history() -> None:
    st.session_state["journey_history"] = []


def _shape(df: pd.DataFrame | None) -> str:
    if df is None:
        return "Not available"
    return f"{df.shape[0]} rows x {df.shape[1]} columns"


def latest_context() -> dict[str, Any]:
    init_history()
    if not st.session_state["journey_history"]:
        return {}
    return st.session_state["journey_history"][-1]
