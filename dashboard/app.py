from __future__ import annotations

import os
import streamlit as st

from dashboard.pages.analytics import render as render_analytics
from dashboard.pages.live_prediction import render as render_live
from dashboard.pages.model_monitoring import render as render_monitoring
from dashboard.pages.overview import render as render_overview
from dashboard.pages.predictions import render as render_predictions

st.set_page_config(page_title="FraudShield", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.main {padding-top: 1rem;}
[data-testid="stSidebar"] {border-right: 1px solid #e7e9ef;}
.block-container {max-width: 1400px;}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🛡️ FraudShield")
st.sidebar.caption("Real-Time Fraud Detection")
page = st.sidebar.radio("Navigation", [
    "Overview",
    "Live Fraud Check",
    "Prediction History",
    "Analytics",
    "Model Monitoring",
])
st.sidebar.divider()
st.sidebar.caption(f"Backend: {os.getenv('BACKEND_URL', 'http://localhost:8000')}")

if page == "Overview":
    render_overview()
elif page == "Live Fraud Check":
    render_live()
elif page == "Prediction History":
    render_predictions()
elif page == "Analytics":
    render_analytics()
else:
    render_monitoring()
