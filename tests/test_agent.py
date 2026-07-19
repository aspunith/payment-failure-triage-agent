"""
Tests for the triage agent.

No API key needed here - call_structured is stubbed, so these exercise the
graph's routing and guardrails rather than the model itself. The guardrails
are deterministic code, so they get deterministic tests instead of an eval
run.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.schemas import (  # noqa: E402
    TransactionContext, Classification, RecoverabilityAssessment, Recommendation,
    FailureClass, Recoverability, ActionType,
)


def _stub(failure_class, recoverability, is_retryable, action,
          retry_after=2, max_retries=3):
    """Build a call_structured stub returning fixed node outputs."""

    def _call(prompt, schema):
        if schema is Classification:
            return Classification(
                failure_class=failure_class, confidence=0.9, reasoning="stub"
            )
        if schema is RecoverabilityAssessment:
            return RecoverabilityAssessment(
                recoverability=recoverability, is_retryable=is_retryable,
                max_retries=max_retries, reasoning="stub",
            )
        return Recommendation(
            action=action, retry_after_minutes=retry_after, reasoning="stub"
        )

    return _call


def _txn(**kw):
    base = dict(
        transaction_id="t", error_code="ERR", error_message="msg",
        amount=100.0, payment_method="card", attempt_number=1,
    )
    base.update(kw)
    return TransactionContext(**base)


def test_transient_failure_routes_to_retry():
    stub = _stub(FailureClass.GATEWAY_TIMEOUT, Recoverability.AUTO_RETRY,
                 True, ActionType.SCHEDULE_RETRY)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(error_code="GATEWAY_TIMEOUT"))

    assert r.recommendation.action == ActionType.SCHEDULE_RETRY
    assert r.recommendation.retry_after_minutes == 2
    assert any("schedule_retry" in c for c in r.tool_calls)


def test_permanent_failure_routes_to_abandon():
    stub = _stub(FailureClass.SUSPECTED_FRAUD, Recoverability.PERMANENT_FAIL,
                 False, ActionType.ABANDON)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(error_code="FRAUD_SUSPECTED", amount=45000.0))

    assert r.recommendation.action == ActionType.ABANDON
    assert "abandon -> terminal" in r.trace


def test_retry_budget_guardrail_suppresses_retry():
    """Attempt 3 of 3 must not produce a retry, even if the model asks for one."""
    stub = _stub(FailureClass.GATEWAY_TIMEOUT, Recoverability.AUTO_RETRY,
                 True, ActionType.SCHEDULE_RETRY)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(attempt_number=3))

    assert r.assessment.is_retryable is False
    assert r.recommendation.action != ActionType.SCHEDULE_RETRY
    assert r.recommendation.retry_after_minutes is None


def test_recommender_cannot_retry_non_retryable_failure():
    """Even a rogue recommender output gets downgraded."""
    stub = _stub(FailureClass.CARD_EXPIRED, Recoverability.CUSTOMER_ACTION,
                 False, ActionType.SCHEDULE_RETRY)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(error_code="CARD_EXPIRED"))

    assert r.recommendation.action == ActionType.REQUEST_NEW_METHOD
    assert r.recommendation.retry_after_minutes is None
    assert any("guardrail" in t for t in r.trace)


def test_classification_failure_degrades_gracefully():
    """An LLM error should not crash the graph, just flag it for review."""
    def _boom(prompt, schema):
        if schema is Classification:
            raise RuntimeError("model unavailable")
        if schema is RecoverabilityAssessment:
            # even if this rogue assessor wants to retry, it shouldn't matter
            return RecoverabilityAssessment(
                recoverability=Recoverability.AUTO_RETRY, is_retryable=True,
                max_retries=3, reasoning="rogue retry",
            )
        return Recommendation(
            action=ActionType.SCHEDULE_RETRY, retry_after_minutes=1, reasoning="stub"
        )

    with patch("src.agent.graph.call_structured", _boom):
        from src.agent.graph import triage
        r = triage(_txn())

    assert r.classification.confidence == 0.0
    assert any("ERROR" in t for t in r.trace)
    assert r.assessment.is_retryable is False
    assert r.recommendation.action != ActionType.SCHEDULE_RETRY
    assert r.recommendation.retry_after_minutes is None


def test_never_retry_class_overrides_assessor():
    """suspected_fraud must route to abandon even if assessor hallucinates retry."""
    stub = _stub(FailureClass.SUSPECTED_FRAUD, Recoverability.AUTO_RETRY,
                 True, ActionType.SCHEDULE_RETRY)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(error_code="FRAUD_SUSPECTED", amount=45000.0))

    assert r.assessment.is_retryable is False
    assert r.assessment.recoverability == Recoverability.PERMANENT_FAIL
    assert r.recommendation.action == ActionType.ABANDON
    assert r.recommendation.retry_after_minutes is None
    assert any("never-retry" in t for t in r.trace)


@pytest.mark.parametrize("failure_class", [
    FailureClass.CARD_EXPIRED,
    FailureClass.INVALID_PAYMENT_DETAILS,
])
def test_never_retry_customer_classes_cannot_schedule_retry(failure_class):
    """Expired/invalid details: assessor retry is clamped; no schedule_retry."""
    stub = _stub(failure_class, Recoverability.AUTO_RETRY,
                 True, ActionType.SCHEDULE_RETRY)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(error_code=failure_class.value.upper()))

    assert r.assessment.is_retryable is False
    assert r.assessment.recoverability == Recoverability.CUSTOMER_ACTION
    assert r.recommendation.action != ActionType.SCHEDULE_RETRY
    assert r.recommendation.retry_after_minutes is None


def test_abandon_dispatches_customer_notify():
    """Abandon isn't a silent dead end - the payer gets notified."""
    stub = _stub(FailureClass.SUSPECTED_FRAUD, Recoverability.PERMANENT_FAIL,
                 False, ActionType.ABANDON)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(error_code="FRAUD_SUSPECTED", amount=45000.0))

    assert r.recommendation.action == ActionType.ABANDON
    assert any("notify_customer" in c for c in r.tool_calls)
    assert any("alert_merchant" in c for c in r.tool_calls)


def test_retry_after_cleared_for_non_retry_actions():
    stub = _stub(FailureClass.MERCHANT_MISCONFIGURATION,
                 Recoverability.MERCHANT_ACTION, False,
                 ActionType.ALERT_MERCHANT, retry_after=10)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(error_code="INVALID_API_KEY"))

    assert r.recommendation.retry_after_minutes is None


@pytest.mark.parametrize("attempt,expect_retryable", [(1, True), (2, True), (3, False)])
def test_retry_budget_boundary(attempt, expect_retryable):
    stub = _stub(FailureClass.GATEWAY_TIMEOUT, Recoverability.AUTO_RETRY,
                 True, ActionType.SCHEDULE_RETRY)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(attempt_number=attempt))

    assert r.assessment.is_retryable is expect_retryable


def test_insufficient_funds_allows_one_retry():
    """First attempt: retry_with_backoff is legitimate, guardrail must not fire."""
    stub = _stub(FailureClass.INSUFFICIENT_FUNDS, Recoverability.RETRY_WITH_BACKOFF,
                 True, ActionType.SCHEDULE_RETRY)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(error_code="INSUFFICIENT_FUNDS", attempt_number=1))

    assert r.assessment.is_retryable is True
    assert r.recommendation.action == ActionType.SCHEDULE_RETRY


def test_insufficient_funds_capped_after_one_retry():
    """Attempt 2, assessor still says retryable - should get overridden anyway.

    Attempt 2 is below MAX_ATTEMPTS (3), so the generic budget guardrail
    wouldn't catch this on its own. Only the insufficient_funds-specific cap
    does.
    """
    stub = _stub(FailureClass.INSUFFICIENT_FUNDS, Recoverability.RETRY_WITH_BACKOFF,
                 True, ActionType.SCHEDULE_RETRY)
    with patch("src.agent.graph.call_structured", stub):
        from src.agent.graph import triage
        r = triage(_txn(error_code="INSUFFICIENT_FUNDS", attempt_number=2))

    assert r.assessment.is_retryable is False
    assert r.assessment.recoverability == Recoverability.CUSTOMER_ACTION
    assert r.recommendation.action != ActionType.SCHEDULE_RETRY
    assert r.recommendation.retry_after_minutes is None
    assert any("insufficient_funds retry limit" in t for t in r.trace)
