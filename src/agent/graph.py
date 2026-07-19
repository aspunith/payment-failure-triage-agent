"""
LangGraph orchestration for the Payment Failure Triage Agent.

Topology:

    classify ──> assess ──> [router] ──> recommend ──> execute_tool ──> END
                               │
                               └──────> abandon ──────────────────────> END

The router is a real conditional edge, not a linear chain: permanent failures
skip recommendation entirely and route to a terminal abandon node. This is the
piece that makes it an agent rather than a prompt pipeline.
"""

from __future__ import annotations

import os
from typing import Literal

from langgraph.graph import StateGraph, END

from .schemas import (
    TriageState,
    TransactionContext,
    Classification,
    RecoverabilityAssessment,
    Recommendation,
    TriageResult,
    FailureClass,
    Recoverability,
    ActionType,
)
from .llm import call_structured
from .tools import schedule_retry, notify_customer, alert_merchant
from .prompts import CLASSIFY_PROMPT, ASSESS_PROMPT, RECOMMEND_PROMPT


MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", "3"))

# Never-retry classes: enforced in code, not left to the assessor prompt.
# Retrying these risks issuer penalties (fraud) or pure waste (expired/invalid).
NEVER_RETRY_CLASSES = frozenset({
    FailureClass.SUSPECTED_FRAUD,
    FailureClass.CARD_EXPIRED,
    FailureClass.INVALID_PAYMENT_DETAILS,
})

# Canonical recoverability once a never-retry class is identified.
_NEVER_RETRY_RECOVERABILITY = {
    FailureClass.SUSPECTED_FRAUD: Recoverability.PERMANENT_FAIL,
    FailureClass.CARD_EXPIRED: Recoverability.CUSTOMER_ACTION,
    FailureClass.INVALID_PAYMENT_DETAILS: Recoverability.CUSTOMER_ACTION,
}


def _apply_never_retry_guardrail(
    result: RecoverabilityAssessment,
    failure_class: FailureClass,
) -> bool:
    """Force non-retryability for never-retry classes. Returns True if applied."""
    if failure_class not in NEVER_RETRY_CLASSES:
        return False
    target = _NEVER_RETRY_RECOVERABILITY[failure_class]
    if (
        not result.is_retryable
        and result.recoverability == target
        and result.max_retries == 0
    ):
        return False

    result.is_retryable = False
    result.max_retries = 0
    result.recoverability = target
    result.reasoning += (
        f" [Guardrail: {failure_class.value} is never-retry; "
        f"forced {result.recoverability.value}.]"
    )
    return True


# insufficient_funds gets exactly one retry_with_backoff, then must escalate to
# the customer (ASSESS_PROMPT states this rule, but a prompt-only rule is what
# caused the original retry-budget bug — this class gets the same code-level
# backstop the never-retry classes already have).
INSUFFICIENT_FUNDS_RETRY_LIMIT = 1


def _apply_insufficient_funds_guardrail(
    result: RecoverabilityAssessment,
    failure_class: FailureClass,
    attempt_number: int,
) -> bool:
    """Cap insufficient_funds at one retry; force customer_action after that."""
    if failure_class != FailureClass.INSUFFICIENT_FUNDS:
        return False
    if attempt_number <= INSUFFICIENT_FUNDS_RETRY_LIMIT or not result.is_retryable:
        return False

    result.is_retryable = False
    result.max_retries = 0
    result.recoverability = Recoverability.CUSTOMER_ACTION
    result.reasoning += (
        f" [Guardrail: insufficient_funds retry limit "
        f"({INSUFFICIENT_FUNDS_RETRY_LIMIT}) reached; forced customer_action.]"
    )
    return True


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def classify_node(state: TriageState) -> TriageState:
    """Map the raw gateway error onto the failure taxonomy."""
    txn = state.txn
    prompt = CLASSIFY_PROMPT.format(
        error_code=txn.error_code,
        error_message=txn.error_message,
        payment_method=txn.payment_method,
        amount=txn.amount,
        currency=txn.currency,
        issuer=txn.issuer or "unknown",
        attempt_number=txn.attempt_number,
    )

    try:
        result = call_structured(prompt, Classification)
        state.classification = result
        state.trace.append(
            f"classify -> {result.failure_class.value} (conf={result.confidence:.2f})"
        )
    except Exception as e:  # noqa: BLE001
        # Fail closed: unclassifiable failures are never auto-retried. assess_node
        # short-circuits when it sees this error prefix.
        state.error = f"classification_failed: {e}"
        state.classification = Classification(
            failure_class=FailureClass.ISSUER_DECLINED,
            confidence=0.0,
            reasoning=f"Classification failed, defaulting to manual review: {e}",
        )
        state.trace.append("classify -> ERROR (defaulted to manual review)")

    return state


def assess_node(state: TriageState) -> TriageState:
    """Decide whether and how this failure can be recovered."""
    txn = state.txn
    cls = state.classification

    # Fail closed on classification failure: do not ask the model, do not retry.
    if state.error and state.error.startswith("classification_failed"):
        state.assessment = RecoverabilityAssessment(
            recoverability=Recoverability.MERCHANT_ACTION,
            is_retryable=False,
            max_retries=0,
            reasoning=(
                "Classification failed; no automatic retry — "
                "escalate for manual review."
            ),
        )
        state.trace.append("assess -> guardrail: classification failed, fail-closed")
        return state

    prompt = ASSESS_PROMPT.format(
        failure_class=cls.failure_class.value,
        classification_reasoning=cls.reasoning,
        attempt_number=txn.attempt_number,
        max_attempts=MAX_ATTEMPTS,
        minutes_since_first=txn.minutes_since_first_attempt,
        payment_method=txn.payment_method,
    )

    try:
        result = call_structured(prompt, RecoverabilityAssessment)

        # Guardrail 1a: never-retry classes cannot be marked retryable, regardless
        # of what the assessor returns. Class identity beats model judgement.
        if _apply_never_retry_guardrail(result, cls.failure_class):
            state.trace.append(
                f"assess -> guardrail: never-retry class ({cls.failure_class.value})"
            )

        # Guardrail 1b: insufficient_funds gets exactly one retry, then must
        # escalate — enforced in code, not left to the assessor's compliance.
        if _apply_insufficient_funds_guardrail(
            result, cls.failure_class, txn.attempt_number
        ):
            state.trace.append(
                "assess -> guardrail: insufficient_funds retry limit reached"
            )

        # Guardrail 1c: the LLM does not get to override the retry budget.
        if txn.attempt_number >= MAX_ATTEMPTS and result.is_retryable:
            result.is_retryable = False
            result.max_retries = 0
            result.recoverability = Recoverability.CUSTOMER_ACTION
            result.reasoning += (
                f" [Guardrail: retry budget exhausted "
                f"({txn.attempt_number}/{MAX_ATTEMPTS}), retry suppressed.]"
            )
            state.trace.append("assess -> guardrail: retry budget exhausted")

        state.assessment = result
        state.trace.append(f"assess -> {result.recoverability.value}")
    except Exception as e:  # noqa: BLE001
        state.error = f"assessment_failed: {e}"
        state.assessment = RecoverabilityAssessment(
            recoverability=Recoverability.MERCHANT_ACTION,
            is_retryable=False,
            max_retries=0,
            reasoning=f"Assessment failed, escalating to merchant: {e}",
        )
        state.trace.append("assess -> ERROR (escalated to merchant)")

    return state


def route_after_assess(state: TriageState) -> Literal["recommend", "abandon"]:
    """Conditional edge: permanent failures skip recommendation."""
    if state.assessment.recoverability == Recoverability.PERMANENT_FAIL:
        return "abandon"
    return "recommend"


def recommend_node(state: TriageState) -> TriageState:
    """Produce a concrete next action."""
    txn = state.txn
    cls = state.classification
    asm = state.assessment

    prompt = RECOMMEND_PROMPT.format(
        failure_class=cls.failure_class.value,
        recoverability=asm.recoverability.value,
        is_retryable=asm.is_retryable,
        attempt_number=txn.attempt_number,
        payment_method=txn.payment_method,
        amount=txn.amount,
        currency=txn.currency,
    )

    try:
        result = call_structured(prompt, Recommendation)

        # Deterministic guardrail: the recommender cannot schedule a retry for
        # a failure the assessor ruled non-retryable (or a never-retry class).
        # Model judgement never overrides a hard business rule.
        suppress_retry = (
            result.action == ActionType.SCHEDULE_RETRY
            and (
                not asm.is_retryable
                or cls.failure_class in NEVER_RETRY_CLASSES
            )
        )
        if suppress_retry:
            downgrade = {
                Recoverability.MERCHANT_ACTION: ActionType.ALERT_MERCHANT,
                Recoverability.PERMANENT_FAIL: ActionType.ABANDON,
            }.get(asm.recoverability, ActionType.REQUEST_NEW_METHOD)

            result.action = downgrade
            result.retry_after_minutes = None
            result.reasoning += (
                " [Guardrail: retry suppressed — assessment marked this failure "
                "non-retryable.]"
            )
            state.trace.append("recommend -> guardrail: retry downgraded")

        # retry_after_minutes is meaningless unless we're actually retrying.
        if result.action != ActionType.SCHEDULE_RETRY:
            result.retry_after_minutes = None

        state.recommendation = result
        state.trace.append(f"recommend -> {result.action.value}")
    except Exception as e:  # noqa: BLE001
        state.error = f"recommendation_failed: {e}"
        state.recommendation = Recommendation(
            action=ActionType.FLAG_FOR_REVIEW,
            reasoning=f"Recommendation failed, flagged for human review: {e}",
        )
        state.trace.append("recommend -> ERROR (flagged for review)")

    return state


def abandon_node(state: TriageState) -> TriageState:
    """Terminal node for permanent failures."""
    cls = state.classification
    merchant_note = None
    if cls and cls.failure_class == FailureClass.SUSPECTED_FRAUD:
        merchant_note = (
            f"Permanent abandon: suspected fraud on txn. "
            f"Classifier: {cls.reasoning}"
        )

    state.recommendation = Recommendation(
        action=ActionType.ABANDON,
        customer_message=(
            "This payment can't be completed with the current method. "
            "Please try a different card or payment option."
        ),
        merchant_note=merchant_note,
        reasoning=(
            "Failure classified as permanent; retrying would waste attempts "
            "and risk issuer-side penalties."
        ),
    )
    state.trace.append("abandon -> terminal")
    return state


def execute_tool_node(state: TriageState) -> TriageState:
    """Dispatch the recommended action to a (mock) downstream tool."""
    rec = state.recommendation
    txn = state.txn
    cls = state.classification

    if rec.action == ActionType.SCHEDULE_RETRY:
        out = schedule_retry(txn.transaction_id, rec.retry_after_minutes or 5)
        state.tool_calls.append(out)
    elif rec.action in (ActionType.PROMPT_REAUTH, ActionType.REQUEST_NEW_METHOD,
                        ActionType.NOTIFY_CUSTOMER):
        out = notify_customer(txn.transaction_id, rec.customer_message or "")
        state.tool_calls.append(out)
    elif rec.action in (ActionType.ALERT_MERCHANT, ActionType.FLAG_FOR_REVIEW):
        out = alert_merchant(txn.transaction_id, rec.merchant_note or rec.reasoning)
        state.tool_calls.append(out)
    elif rec.action == ActionType.ABANDON:
        # Still no retry — but silence is wrong. Tell the payer, and alert
        # merchant risk ops on fraud so abandon is an action, not a dead end.
        if rec.customer_message:
            state.tool_calls.append(
                notify_customer(txn.transaction_id, rec.customer_message)
            )
        if cls and cls.failure_class == FailureClass.SUSPECTED_FRAUD:
            state.tool_calls.append(
                alert_merchant(
                    txn.transaction_id,
                    rec.merchant_note or rec.reasoning,
                )
            )
        if not state.tool_calls:
            state.tool_calls.append(f"no_tool_dispatched(action={rec.action.value})")
    else:
        state.tool_calls.append(f"no_tool_dispatched(action={rec.action.value})")

    state.trace.append(f"execute_tool -> {len(state.tool_calls)} call(s)")
    return state


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph():
    """Compile the triage graph."""
    g = StateGraph(TriageState)

    g.add_node("classify", classify_node)
    g.add_node("assess", assess_node)
    g.add_node("recommend", recommend_node)
    g.add_node("abandon", abandon_node)
    g.add_node("execute_tool", execute_tool_node)

    g.set_entry_point("classify")
    g.add_edge("classify", "assess")
    g.add_conditional_edges(
        "assess",
        route_after_assess,
        {"recommend": "recommend", "abandon": "abandon"},
    )
    g.add_edge("recommend", "execute_tool")
    g.add_edge("abandon", "execute_tool")
    g.add_edge("execute_tool", END)

    return g.compile()


_GRAPH = None


def triage(txn: TransactionContext) -> TriageResult:
    """Run the full triage pipeline for one transaction."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()

    initial = TriageState(txn=txn)
    final = _GRAPH.invoke(initial)

    # LangGraph returns a dict-like; normalise back to our model.
    if isinstance(final, dict):
        final = TriageState(**final)

    return TriageResult(
        transaction_id=txn.transaction_id,
        classification=final.classification,
        assessment=final.assessment,
        recommendation=final.recommendation,
        trace=final.trace,
        tool_calls=final.tool_calls,
    )
