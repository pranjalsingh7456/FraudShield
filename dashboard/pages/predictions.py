from __future__ import annotations

import streamlit as st

from dashboard.components.tables import prediction_table
from dashboard.utils import api_get


def render():
    st.title("Prediction History")
    risk = st.selectbox("Risk filter", ["ALL", "LOW", "MEDIUM", "HIGH"])
    limit = st.slider("Rows", 10, 200, 50)
    if st.button("Refresh", type="secondary"):
        st.rerun()
    try:
        params = {"limit": limit}
        if risk != "ALL":
            params["risk"] = risk
        data = api_get("/predictions", **params)
    except Exception as exc:
        st.error(f"Could not load history: {exc}")
        return
    prediction_table(data.get("items", []))

    for item in data.get("items", [])[:10]:
        with st.expander(f"{item['transaction_id']} — {item['risk_level']} — {item['fraud_probability']:.2%}"):
            st.json(item)
