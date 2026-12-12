from __future__ import annotations

import streamlit as st

from dashboard.utils import api_post


FEATURE_LABELS = {
    "numeric__amount": "Transaction Amount",
    "numeric__log_amount": "Log Transaction Amount",
    "numeric__step": "Transaction Time Step",
    "numeric__transaction_hour": "Transaction Hour",
    "numeric__sender_previous_count": "Sender Transaction History",
    "numeric__sender_previous_avg_amount": "Sender Average Amount",
    "numeric__amount_vs_sender_avg": "Amount vs Sender History",
    "numeric__time_since_previous_transaction": "Time Since Previous Transaction",
    "numeric__receiver_previous_count": "Receiver Transaction History",
    "categorical__type_CASH_IN": "Transaction Type: CASH_IN",
    "categorical__type_CASH_OUT": "Transaction Type: CASH_OUT",
    "categorical__type_DEBIT": "Transaction Type: DEBIT",
    "categorical__type_PAYMENT": "Transaction Type: PAYMENT",
    "categorical__type_TRANSFER": "Transaction Type: TRANSFER",
}


def render():
    st.title("Live Fraud Check")
    st.caption(
        "Enter a PaySim-compatible transaction and send it to the ML API."
    )

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)

        with c1:
            amount = st.number_input(
                "Transaction amount",
                min_value=0.01,
                value=2500.0,
                step=100.0,
            )

            step = st.number_input(
                "Time step (hour)",
                min_value=1,
                max_value=100000,
                value=24,
                step=1,
            )

        with c2:
            transaction_type = st.selectbox(
                "Transaction type",
                [
                    "PAYMENT",
                    "TRANSFER",
                    "CASH_OUT",
                    "CASH_IN",
                    "DEBIT",
                ],
            )

            is_flagged = st.selectbox(
                "Existing rule flag",
                [0, 1],
                index=0,
                help="PaySim's isFlaggedFraud field",
            )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return

    try:
        result = api_post(
            "/predict",
            {
                "amount": amount,
                "transaction_type": transaction_type,
                "step": int(step),
                "is_flagged_fraud": int(is_flagged),
            },
        )
    except Exception as exc:
        st.error(f"Prediction request failed: {exc}")
        return

    st.divider()

    # -----------------------------
    # Prediction summary
    # -----------------------------

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Fraud Probability",
            f"{result['fraud_probability']:.2%}",
        )

    with c2:
        st.metric(
            "Risk Level",
            result["risk_level"],
        )

    with c3:
        st.metric(
            "Decision",
            result["decision"],
        )

    st.success(
        f"Transaction ID: {result['transaction_id']}"
    )

    if result.get("demo_warning"):
        st.warning(result["demo_warning"])

    # -----------------------------
    # SHAP explanation
    # -----------------------------

    st.subheader("Why did the model make this decision?")
    st.caption(
        "SHAP shows how individual features influenced the model's fraud score."
    )

    explanation = result.get("explanation", [])

    if explanation:
        for item in explanation:
            feature = item.get("feature", "Unknown feature")
            impact = float(item.get("impact", 0))

            readable_name = FEATURE_LABELS.get(
                feature,
                feature.replace("numeric__", "")
                .replace("categorical__", "")
                .replace("_", " ")
                .title(),
            )

            if impact > 0:
                direction = "↑ increases fraud risk"
            else:
                direction = "↓ decreases fraud risk"

            left, right = st.columns([3, 1])

            with left:
                st.write(f"**{readable_name}**")
                st.caption(direction)

            with right:
                st.write(f"**{impact:+.3f}**")

            st.progress(
                min(abs(impact) / max(abs(float(explanation[0]["impact"])), 0.000001), 1.0)
            )

    else:
        st.info(
            "No explanation was returned for this model prediction."
        )

    # -----------------------------
    # Technical information
    # -----------------------------

    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        st.caption(
            f"Persisted to database: {result['persisted']}"
        )

    with c2:
        st.caption(
            f"Model version: {result['model_version']}"
        )
