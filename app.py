"""
Streamlit demo for the Payment Failure Triage Agent.

Kept deliberately plain - the brief wants core logic over surface polish, so
this just needs to make the agent's reasoning legible: what it decided, why,
and what it did about it.
"""

import json
from pathlib import Path

import streamlit as st

from src.agent.schemas import TransactionContext
from src.agent.graph import triage

st.set_page_config(page_title="Payment Failure Triage Agent", layout="wide")

st.markdown(
    """
    <style>
    h1 { font-size: 2.05rem !important; font-weight: 700 !important; }
    h2, h3 { font-weight: 600 !important; }
    [data-testid="stMetricValue"] { font-size: 1.6rem !important; }
    [data-testid="stMetricLabel"] { font-size: 0.85rem !important; opacity: 0.75; }
    </style>
    """,
    unsafe_allow_html=True,
)

RECOV_COLOR = {
    "auto_retry": "#1a7f37",
    "retry_with_backoff": "#9a6700",
    "customer_action": "#0969da",
    "merchant_action": "#8250df",
    "permanent_fail": "#cf222e",
}

PRESETS = {
    "Gateway timeout (transient)": {
        "error_code": "GATEWAY_TIMEOUT",
        "error_message": "Upstream gateway did not respond within 30s",
        "payment_method": "card", "amount": 2499.0, "attempt_number": 1,
        "minutes_since_first_attempt": 0, "issuer": "HDFC",
    },
    "Suspected fraud (never retry)": {
        "error_code": "FRAUD_SUSPECTED",
        "error_message": "Transaction flagged as fraudulent by issuer",
        "payment_method": "card", "amount": 45000.0, "attempt_number": 1,
        "minutes_since_first_attempt": 0, "issuer": "HDFC",
    },
    "Expired card (needs customer)": {
        "error_code": "CARD_EXPIRED", "error_message": "Card has expired",
        "payment_method": "card", "amount": 799.0, "attempt_number": 1,
        "minutes_since_first_attempt": 0, "issuer": "SBI",
    },
    "Retry budget exhausted": {
        "error_code": "GATEWAY_TIMEOUT",
        "error_message": "Gateway timeout on final permitted attempt",
        "payment_method": "card", "amount": 3400.0, "attempt_number": 3,
        "minutes_since_first_attempt": 45, "issuer": "SBI",
    },
    "Merchant misconfiguration": {
        "error_code": "INVALID_API_KEY",
        "error_message": "Merchant API key is invalid or revoked",
        "payment_method": "card", "amount": 599.0, "attempt_number": 1,
        "minutes_since_first_attempt": 0, "issuer": None,
    },
}

st.title("Payment Failure Triage Agent")
st.caption(
    "A failed payment arrives as an opaque gateway code. This agent classifies "
    "the root cause, decides whether it can be recovered, and dispatches the "
    "next action, with every step traceable."
)

left, right = st.columns([1, 1.4])

with left:
    st.subheader("Failed transaction")

    preset_name = st.selectbox("Load an example", ["(custom)"] + list(PRESETS))
    p = PRESETS.get(preset_name, {})

    error_code = st.text_input("Gateway error code", p.get("error_code", ""))
    error_message = st.text_area("Gateway error message", p.get("error_message", ""), height=70)
    method = st.selectbox(
        "Payment method", ["card", "upi", "netbanking", "wallet", "emi"],
        index=["card", "upi", "netbanking", "wallet", "emi"].index(p.get("payment_method", "card")),
    )
    amount = st.number_input("Amount (INR)", value=float(p.get("amount", 1000.0)), step=100.0)
    attempt = st.number_input("Attempt number", 1, 5, int(p.get("attempt_number", 1)))
    mins = st.number_input("Minutes since first attempt", 0, 600,
                           int(p.get("minutes_since_first_attempt", 0)))
    issuer = st.text_input("Issuer (optional)", p.get("issuer") or "")

    run = st.button("Triage this failure", type="primary", use_container_width=True)

with right:
    if run:
        if not error_code.strip():
            st.warning("Enter a gateway error code to triage.")
            st.stop()

        txn = TransactionContext(
            transaction_id="txn_demo",
            error_code=error_code.strip(),
            error_message=error_message.strip() or error_code.strip(),
            amount=amount,
            payment_method=method,
            attempt_number=int(attempt),
            minutes_since_first_attempt=int(mins),
            issuer=issuer.strip() or None,
        )

        with st.spinner("Running triage graph..."):
            try:
                res = triage(txn)
            except Exception as e:  # noqa: BLE001
                st.error(f"Triage failed: {e}")
                st.stop()

        c = res.classification
        a = res.assessment
        r = res.recommendation

        st.subheader("Decision")
        m1, m2, m3 = st.columns(3)
        m1.metric("Root Cause", c.failure_class.value.replace("_", " ").title())
        m2.metric("Confidence", f"{c.confidence:.0%}")
        m3.metric("Action", r.action.value.replace("_", " ").title())

        color = RECOV_COLOR.get(a.recoverability.value, "#57606a")
        st.markdown(
            f"<div style='padding:8px 12px;border-left:4px solid {color};"
            f"background:rgba(127,127,127,0.07);margin:8px 0 16px 0;'>"
            f"<strong>Recoverability:</strong> {a.recoverability.value.replace('_',' ').title()}"
            f"&nbsp;&nbsp;|&nbsp;&nbsp;<strong>Retryable:</strong> {a.is_retryable}"
            f"{f'&nbsp;&nbsp;|&nbsp;&nbsp;<strong>Retry In:</strong> {r.retry_after_minutes} min' if r.retry_after_minutes else ''}"
            f"</div>",
            unsafe_allow_html=True,
        )

        if r.customer_message:
            st.markdown("**Message to payer**")
            st.info(r.customer_message)
        if r.merchant_note:
            st.markdown("**Note to merchant**")
            st.warning(r.merchant_note)

        st.markdown("**Reasoning**")
        st.markdown(f"**Classification:** {c.reasoning}")
        st.markdown(f"**Recoverability:** {a.reasoning}")
        st.markdown(f"**Action:** {r.reasoning}")

        with st.expander("Execution trace and tool calls"):
            for step in res.trace:
                st.text(f"  {step}")
            st.markdown("---")
            for call in res.tool_calls:
                st.code(call, language="text")

        with st.expander("Raw structured output"):
            st.json(json.loads(res.model_dump_json()))
    else:
        st.info("Pick an example on the left, or enter a gateway error, then run triage.")

st.markdown("---")
st.caption(
    "Evaluation results for this agent are in `eval_results.json`: "
    "classification accuracy, recoverability accuracy, LLM-as-a-judge action "
    "scoring, and a hard safety check that no never-retry failure is ever retried."
)
