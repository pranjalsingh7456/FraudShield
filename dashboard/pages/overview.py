from __future__ import annotations

import streamlit as st

from dashboard.components.cards import metric_card
from dashboard.components.charts import risk_bar_chart, type_chart
from dashboard.components.tables import prediction_table
from dashboard.utils import api_get


def render():
    st.title("Fraud Detection Dashboard")
    st.caption("Monitor predictions, risk levels and model status.")
    try:
        summary = api_get("/analytics")
        history = api_get("/predictions", limit=8)
    except Exception as exc:
        st.error(f"Backend unavailable: {exc}")
        st.info("Start FastAPI with `uvicorn api.main:app --reload`.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total Predictions", f"{summary['total_predictions']:,}")
    with c2: metric_card("High Risk", f"{summary['high_risk']:,}")
    with c3: metric_card("Review Queue", f"{summary['medium_risk']:,}")
    with c4: metric_card("Avg Fraud Probability", f"{summary['average_fraud_probability']:.2%}")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Risk Distribution")
        risk_bar_chart(summary)
    with right:
        st.subheader("Transactions by Type")
        type_chart(summary)

    st.subheader("Recent Predictions")
    prediction_table(history.get("items", []))
