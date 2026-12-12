from __future__ import annotations

import streamlit as st


def metric_card(label: str, value: str, help_text: str = ""):
    st.metric(label=label, value=value, help=help_text or None)
