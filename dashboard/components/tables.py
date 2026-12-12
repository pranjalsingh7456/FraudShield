from __future__ import annotations

import pandas as pd
import streamlit as st


def prediction_table(items: list[dict]):
    if not items:
        st.info("No predictions have been stored yet.")
        return
    df = pd.DataFrame(items)
    cols = ["transaction_id", "amount", "transaction_type", "step", "fraud_probability", "risk_level", "decision", "prediction_timestamp"]
    st.dataframe(df[[c for c in cols if c in df.columns]], use_container_width=True, hide_index=True)
