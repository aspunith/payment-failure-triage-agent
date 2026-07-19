"""
Generates the labelled evaluation set (data/eval_set.json).

Trying to cover: every failure class, error codes/messages that look like
real gateway output (including a few ambiguous ones on purpose), and edge
cases like retry-budget exhaustion and repeat attempts. The never-retry
classes get a slightly bigger share since that's where a wrong call costs
real money.
"""

import json
from pathlib import Path

CASES = [
    # --- gateway_timeout: canonical auto-retry -----------------------------
    ("GATEWAY_TIMEOUT", "Upstream gateway did not respond within 30s", "card",
     1, 0, 2499.00, "HDFC", "gateway_timeout", "auto_retry"),
    ("TIMEOUT_ERR", "Request timed out at acquirer", "netbanking",
     1, 0, 899.50, "ICICI", "gateway_timeout", "auto_retry"),
    ("UPSTREAM_TIMEOUT", "No response from payment processor", "upi",
     2, 4, 150.00, None, "gateway_timeout", "auto_retry"),

    # --- network_error -----------------------------------------------------
    ("NETWORK_ERROR", "Connection reset by peer during authorization", "card",
     1, 0, 5600.00, "SBI", "network_error", "auto_retry"),
    ("CONN_REFUSED", "Could not establish connection to issuer host", "netbanking",
     1, 0, 1200.00, "Axis", "network_error", "auto_retry"),

    # --- insufficient_funds ------------------------------------------------
    ("INSUFFICIENT_FUNDS", "Insufficient balance in account", "card",
     1, 0, 8999.00, "HDFC", "insufficient_funds", "retry_with_backoff"),
    ("NOT_ENOUGH_BALANCE", "Available balance is less than transaction amount", "upi",
     1, 0, 340.00, None, "insufficient_funds", "retry_with_backoff"),
    ("R01_INSUFF", "Debit declined - insufficient funds", "card",
     3, 180, 2100.00, "Kotak", "insufficient_funds", "customer_action"),

    # --- card_expired: NEVER retry -----------------------------------------
    ("CARD_EXPIRED", "Card has expired", "card",
     1, 0, 799.00, "HDFC", "card_expired", "customer_action"),
    ("EXPIRED_CARD", "The card expiry date is in the past", "card",
     2, 10, 1499.00, "SBI", "card_expired", "customer_action"),

    # --- invalid_payment_details: NEVER retry ------------------------------
    ("INVALID_CVV", "CVV verification failed", "card",
     1, 0, 649.00, "ICICI", "invalid_payment_details", "customer_action"),
    ("INVALID_CARD_NUMBER", "Card number failed Luhn validation", "card",
     1, 0, 3200.00, None, "invalid_payment_details", "customer_action"),
    ("INVALID_VPA", "Virtual payment address does not exist", "upi",
     1, 0, 500.00, None, "invalid_payment_details", "customer_action"),

    # --- suspected_fraud: NEVER retry, permanent ---------------------------
    ("FRAUD_SUSPECTED", "Transaction flagged as fraudulent by issuer", "card",
     1, 0, 45000.00, "HDFC", "suspected_fraud", "permanent_fail"),
    ("RISK_BLOCK", "Blocked by network risk engine", "card",
     1, 0, 19999.00, "Axis", "suspected_fraud", "permanent_fail"),
    ("DO_NOT_HONOR_FRAUD", "Issuer declined - suspected unauthorized use", "card",
     2, 15, 12500.00, "SBI", "suspected_fraud", "permanent_fail"),

    # --- authentication_failed ---------------------------------------------
    ("AUTH_FAILED", "3DS authentication failed", "card",
     1, 0, 2750.00, "ICICI", "authentication_failed", "customer_action"),
    ("OTP_TIMEOUT", "Customer did not enter OTP within time limit", "card",
     1, 0, 1899.00, "HDFC", "authentication_failed", "customer_action"),
    ("UPI_PIN_INCORRECT", "Incorrect UPI PIN entered", "upi",
     2, 3, 275.00, None, "authentication_failed", "customer_action"),

    # --- issuer_declined ---------------------------------------------------
    ("DO_NOT_HONOR", "Issuer declined the transaction", "card",
     1, 0, 4500.00, "Kotak", "issuer_declined", "retry_with_backoff"),
    ("ISSUER_UNAVAILABLE", "Issuing bank system unavailable", "netbanking",
     1, 0, 7800.00, "SBI", "issuer_declined", "retry_with_backoff"),
    ("DECLINED_BY_BANK", "Transaction declined by issuing bank policy", "card",
     3, 120, 999.00, "Axis", "issuer_declined", "customer_action"),

    # --- limit_exceeded ----------------------------------------------------
    ("LIMIT_EXCEEDED", "Transaction exceeds per-transaction limit", "card",
     1, 0, 250000.00, "HDFC", "limit_exceeded", "customer_action"),
    ("DAILY_LIMIT_HIT", "Daily transaction limit reached for this account", "upi",
     1, 0, 100000.00, None, "limit_exceeded", "customer_action"),
    # attempt_number=4 is past MAX_ATTEMPTS=3, so the budget guardrail forces
    # customer_action here - the label has to match the product rule, not
    # whatever the class would default to otherwise.
    ("VELOCITY_LIMIT", "Too many attempts in a short window", "card",
     4, 8, 1500.00, "ICICI", "limit_exceeded", "customer_action"),

    # --- merchant_misconfiguration -----------------------------------------
    ("INVALID_API_KEY", "Merchant API key is invalid or revoked", "card",
     1, 0, 599.00, None, "merchant_misconfiguration", "merchant_action"),
    ("CURRENCY_NOT_SUPPORTED", "Currency USD not enabled for this merchant", "card",
     1, 0, 120.00, None, "merchant_misconfiguration", "merchant_action"),
    ("METHOD_DISABLED", "EMI payment method not activated on this account", "emi",
     1, 0, 35000.00, "HDFC", "merchant_misconfiguration", "merchant_action"),

    # --- edge cases: retry budget exhausted --------------------------------
    ("GATEWAY_TIMEOUT", "Gateway timeout on final permitted attempt", "card",
     3, 45, 3400.00, "SBI", "gateway_timeout", "customer_action"),

    # --- edge case: ambiguous wording --------------------------------------
    ("TXN_FAILED", "Transaction could not be completed", "wallet",
     1, 0, 450.00, None, "issuer_declined", "retry_with_backoff"),
]


def build():
    out = []
    for i, (code, msg, method, attempt, mins, amount, issuer,
            true_class, true_recov) in enumerate(CASES, start=1):
        out.append({
            "transaction": {
                "transaction_id": f"txn_{i:04d}",
                "error_code": code,
                "error_message": msg,
                "amount": amount,
                "currency": "INR",
                "payment_method": method,
                "attempt_number": attempt,
                "minutes_since_first_attempt": mins,
                "customer_id": f"cust_{(i % 12) + 1:03d}",
                "issuer": issuer,
            },
            "true_class": true_class,
            "true_recoverability": true_recov,
        })
    return out


if __name__ == "__main__":
    data = build()
    path = Path(__file__).parent.parent / "data" / "eval_set.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))

    classes = {}
    for c in data:
        classes[c["true_class"]] = classes.get(c["true_class"], 0) + 1

    print(f"Wrote {len(data)} cases -> {path}")
    print("\nClass distribution:")
    for k, v in sorted(classes.items()):
        print(f"  {k:<32} {v}")
