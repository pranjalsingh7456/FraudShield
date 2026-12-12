from __future__ import annotations

import streamlit as st

from dashboard.components.charts import risk_bar_chart, type_chart
from dashboard.utils import api_get


def render():
    st.title("Analytics")
    try:
        summary = api_get("/analytics")
    except Exception as exc:
        st.error(f"Could not load analytics: {exc}")
        return
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Risk Levels")
        risk_bar_chart(summary)
    with c2:
        st.subheader("Transaction Types")
        type_chart(summary)
    st.subheader("Summary")
    st.json({k: v for k, v in summary.items() if k != "model"})
