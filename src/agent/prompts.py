"""
Prompts for each graph node.

Every prompt spells out the closed label set and asks for strict JSON back.
No fine-tuning, just grounded prompting over a fixed taxonomy — good enough
to keep classification reliable and easy to audit.
"""

CLASSIFY_PROMPT = """You are a payment failure triage specialist. Classify the \
root cause of this failed payment into exactly one category.

TRANSACTION
- Gateway error code: {error_code}
- Gateway error message: {error_message}
- Payment method: {payment_method}
- Amount: {amount} {currency}
- Issuer: {issuer}
- Attempt number: {attempt_number}

TAXONOMY (choose exactly one)
- insufficient_funds: payer's account lacks balance/credit
- card_expired: card past expiry date
- authentication_failed: 3DS/OTP/PIN verification failed or timed out
- issuer_declined: bank declined for risk/policy reasons, with no fraud, \
security, or risk-engine language named (e.g. generic "do not honor", policy \
decline)
- suspected_fraud: the error names fraud, unauthorized use, or an explicit \
security/risk-engine action (e.g. "fraud", "unauthorized", "risk engine", \
"security block") — the underlying reason may be undisclosed, but the \
language itself flags risk or security, not routine policy
- gateway_timeout: payment gateway did not respond in time
- network_error: connectivity/transport failure between systems
- invalid_payment_details: wrong card number, CVV, expiry, or VPA
- limit_exceeded: per-transaction or daily/velocity cap hit
- merchant_misconfiguration: merchant-side setup problem (bad API key, \
unsupported currency, disabled method)

RULES
- Choose the most specific category the evidence supports.
- Infer suspected_fraud only when the error names fraud, unauthorized \
activity, or an explicit risk/security-engine action — never from amount or \
payment method alone.
- If the error is ambiguous between a transient and a terminal cause, prefer \
the transient one and reflect that in a lower confidence score.
- confidence reflects how strongly the evidence supports the label (0.0-1.0).

Respond with JSON only:
{{"failure_class": "<category>", "confidence": <float>, "reasoning": "<one or \
two sentences>"}}"""


ASSESS_PROMPT = """You are assessing whether a failed payment can be recovered.

FAILURE
- Category: {failure_class}
- Classifier reasoning: {classification_reasoning}
- Attempt number: {attempt_number} of {max_attempts} allowed
- Minutes since first attempt: {minutes_since_first}
- Payment method: {payment_method}

RECOVERABILITY OPTIONS (choose exactly one)
- auto_retry: transient, safe to retry immediately
- retry_with_backoff: transient, but needs a delay before retrying
- customer_action: the payer must do something (re-auth, add funds, new card)
- merchant_action: the merchant must fix configuration
- permanent_fail: retrying cannot succeed; stop

RULES
- Never recommend retrying a card_expired, invalid_payment_details, or \
suspected_fraud failure — those need action, not repetition.
- gateway_timeout and network_error are the canonical auto_retry cases.
- insufficient_funds is retry_with_backoff at most once, then customer_action.
- issuer_declined is retry_with_backoff on the first attempt (issuer-side \
risk/policy holds often clear on their own); once it has already been \
retried and declined again, treat as customer_action.
- suspected_fraud is never auto-retried under any circumstance.
- max_retries must be 0 if is_retryable is false.

Respond with JSON only:
{{"recoverability": "<option>", "is_retryable": <bool>, "max_retries": <int>, \
"reasoning": "<one or two sentences>"}}"""


RECOMMEND_PROMPT = """You are deciding the concrete next action for a failed \
payment.

CONTEXT
- Failure category: {failure_class}
- Recoverability: {recoverability}
- Retryable: {is_retryable}
- Attempt number: {attempt_number}
- Payment method: {payment_method}
- Amount: {amount} {currency}

ACTIONS (choose exactly one)
- schedule_retry: queue an automatic retry
- prompt_reauth: ask the payer to re-authenticate (OTP/3DS)
- request_new_method: ask the payer for a different card/method
- notify_customer: inform the payer without requesting a specific fix
- alert_merchant: notify the merchant of a configuration problem
- flag_for_review: escalate to a human
- abandon: stop, no further action

RULES
- Only use schedule_retry when Retryable is true.
- retry_after_minutes is required for schedule_retry, otherwise null.
- customer_message must be plain language a payer would understand — no error \
codes, no internal jargon. Null if the action does not face the customer.
- merchant_note is for internal use and may be technical. Null if not \
merchant-facing.

Respond with JSON only:
{{"action": "<action>", "retry_after_minutes": <int or null>, \
"customer_message": "<string or null>", "merchant_note": "<string or null>", \
"reasoning": "<one or two sentences>"}}"""
