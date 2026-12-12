from __future__ import annotations

import pandas as pd
import streamlit as st


def risk_bar_chart(summary: dict):
    df = pd.DataFrame({
        "Risk": ["LOW", "MEDIUM", "HIGH"],
        "Count": [summary.get("low_risk", 0), summary.get("medium_risk", 0), summary.get("high_risk", 0)],
    }).set_index("Risk")
    st.bar_chart(df)


def type_chart(summary: dict):
    data = summary.get("predictions_by_type", {})
    df = pd.DataFrame({"Transactions": data}).sort_values("Transactions", ascending=False)
    st.bar_chart(df)
