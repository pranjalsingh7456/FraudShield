from __future__ import annotations

import streamlit as st

from dashboard.utils import api_get


def render():
    st.title("Model Monitoring")
    try:
        info = api_get("/model-info")
    except Exception as exc:
        st.error(f"Could not load model metadata: {exc}")
        return
    if info.get("demo"):
        st.warning("The currently bundled artifact is a smoke-test model. Train the real PaySim model before portfolio deployment.")
    st.subheader(info.get("model_name", "Unknown model"))
    st.write(f"Version: **{info.get('model_version', 'unknown')}**")
    metrics = info.get("metrics") or {}
    comparison = info.get("model_comparison") or []
    if metrics:
        st.json(metrics)
    if comparison:
        st.write("Model comparison from the latest real training run")
        st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.subheader("Training / data notes")
    st.write(info.get("limitations", info.get("warning", "No metadata notes available.")))
