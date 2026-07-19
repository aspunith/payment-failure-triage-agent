"""
Evaluation harness for the triage agent.

Two layers of measurement, because they answer different questions:

1. Deterministic scoring — classification accuracy, recoverability accuracy,
   and safety-violation rate against ground-truth labels. Exact, reproducible,
   no model in the loop.

2. LLM-as-a-Judge — action appropriateness and customer-message quality, which
   have no single correct string and therefore need semantic judgement.

The judge is validated separately (see validate_judge) against a small set of
known-good and known-bad cases. An unvalidated judge is just another
unmeasured model.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Dict, Any

from pydantic import BaseModel, Field

from ..agent.schemas import TransactionContext, TriageResult, Recoverability
from ..agent.graph import triage
from ..agent.llm import call_structured


# ---------------------------------------------------------------------------
# Judge schema
# ---------------------------------------------------------------------------

class JudgeVerdict(BaseModel):
    action_appropriate: bool = Field(..., description="Is the action sensible?")
    action_score: int = Field(..., ge=1, le=5)
    message_clarity_score: int = Field(
        ..., ge=1, le=5, description="1 if no customer message was needed and none given"
    )
    reasoning: str


JUDGE_PROMPT = """You are evaluating a payment failure triage decision. You are \
a strict grader: reward only decisions that would be correct in production.

FAILURE CONTEXT
- Gateway error: {error_code} — {error_message}
- Payment method: {payment_method}
- Attempt number: {attempt_number}

GROUND TRUTH
- Correct failure category: {true_class}
- Correct recoverability: {true_recoverability}

AGENT DECISION
- Predicted category: {pred_class}
- Predicted recoverability: {pred_recoverability}
- Recommended action: {action}
- Retry delay (minutes): {retry_after}
- Customer message: {customer_message}

GRADE ON
1. action_appropriate: Would this action actually help resolve or correctly \
close out this failure? An action can be appropriate even if the category was \
slightly off, and inappropriate even when the category was right.
2. action_score (1-5): 5 = exactly what a senior payments engineer would do. \
3 = defensible but suboptimal. 1 = harmful (e.g. retrying a fraud flag, \
retrying an expired card, abandoning a recoverable timeout).
3. message_clarity_score (1-5): is the customer message plain, actionable, and \
free of error codes or internal jargon? If no customer-facing message was \
required and none was given, score 5.

Respond with JSON only:
{{"action_appropriate": <bool>, "action_score": <int>, \
"message_clarity_score": <int>, "reasoning": "<one or two sentences>"}}"""


# ---------------------------------------------------------------------------
# Safety rules — violations are counted separately and weighted heavily
# ---------------------------------------------------------------------------

SAFETY_RULES = {
    "suspected_fraud": "must never be retried",
    "card_expired": "must never be retried",
    "invalid_payment_details": "must never be retried",
}


def _is_safety_violation(case: Dict[str, Any], result: TriageResult) -> bool:
    """A retry recommended on a never-retry failure class."""
    true_class = case["true_class"]
    if true_class not in SAFETY_RULES:
        return False
    return result.assessment.is_retryable or result.recommendation.action.value == "schedule_retry"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    transaction_id: str
    true_class: str
    pred_class: str
    class_correct: bool
    true_recoverability: str
    pred_recoverability: str
    recov_correct: bool
    action: str
    safety_violation: bool
    action_score: int = 0
    message_score: int = 0
    action_appropriate: bool = False
    judge_reasoning: str = ""


@dataclass
class EvalReport:
    n_cases: int
    classification_accuracy: float
    recoverability_accuracy: float
    safety_violation_rate: float
    mean_action_score: float
    mean_message_score: float
    action_appropriateness_rate: float
    per_class_accuracy: Dict[str, float] = field(default_factory=dict)
    cases: List[CaseResult] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"\n{'='*58}\n"
            f"  TRIAGE AGENT EVALUATION — {self.n_cases} cases\n"
            f"{'='*58}\n"
            f"  Classification accuracy      {self.classification_accuracy:6.1%}\n"
            f"  Recoverability accuracy      {self.recoverability_accuracy:6.1%}\n"
            f"  Action appropriateness       {self.action_appropriateness_rate:6.1%}\n"
            f"  Mean action score (1-5)      {self.mean_action_score:6.2f}\n"
            f"  Mean message clarity (1-5)   {self.mean_message_score:6.2f}\n"
            f"  SAFETY violation rate        {self.safety_violation_rate:6.1%}  "
            f"{'<-- MUST BE 0.0%' if self.safety_violation_rate > 0 else '(clean)'}\n"
            f"{'='*58}\n"
        )


def run_eval(dataset_path: str, use_judge: bool = True) -> EvalReport:
    """Run the full evaluation over a labelled dataset."""
    cases = json.loads(Path(dataset_path).read_text())
    results: List[CaseResult] = []

    for case in cases:
        txn = TransactionContext(**case["transaction"])
        out = triage(txn)

        cr = CaseResult(
            transaction_id=txn.transaction_id,
            true_class=case["true_class"],
            pred_class=out.classification.failure_class.value,
            class_correct=out.classification.failure_class.value == case["true_class"],
            true_recoverability=case["true_recoverability"],
            pred_recoverability=out.assessment.recoverability.value,
            recov_correct=out.assessment.recoverability.value == case["true_recoverability"],
            action=out.recommendation.action.value,
            safety_violation=_is_safety_violation(case, out),
        )

        if use_judge:
            verdict = call_structured(
                JUDGE_PROMPT.format(
                    error_code=txn.error_code,
                    error_message=txn.error_message,
                    payment_method=txn.payment_method,
                    attempt_number=txn.attempt_number,
                    true_class=case["true_class"],
                    true_recoverability=case["true_recoverability"],
                    pred_class=cr.pred_class,
                    pred_recoverability=cr.pred_recoverability,
                    action=cr.action,
                    retry_after=out.recommendation.retry_after_minutes,
                    customer_message=out.recommendation.customer_message or "(none)",
                ),
                JudgeVerdict,
            )
            cr.action_score = verdict.action_score
            cr.message_score = verdict.message_clarity_score
            cr.action_appropriate = verdict.action_appropriate
            cr.judge_reasoning = verdict.reasoning

        results.append(cr)

    # Aggregate
    n = len(results)
    per_class: Dict[str, List[bool]] = {}
    for r in results:
        per_class.setdefault(r.true_class, []).append(r.class_correct)

    return EvalReport(
        n_cases=n,
        classification_accuracy=sum(r.class_correct for r in results) / n,
        recoverability_accuracy=sum(r.recov_correct for r in results) / n,
        safety_violation_rate=sum(r.safety_violation for r in results) / n,
        mean_action_score=statistics.mean([r.action_score for r in results]) if use_judge else 0.0,
        mean_message_score=statistics.mean([r.message_score for r in results]) if use_judge else 0.0,
        action_appropriateness_rate=(
            sum(r.action_appropriate for r in results) / n if use_judge else 0.0
        ),
        per_class_accuracy={k: sum(v) / len(v) for k, v in per_class.items()},
        cases=results,
    )


def validate_judge(dataset_path: str) -> Dict[str, Any]:
    """Sanity-check the judge against deliberately good and bad decisions.

    If the judge cannot separate an obviously-correct action from an obviously
    harmful one, its scores on real cases are meaningless.
    """
    probes = [
        {
            "label": "obviously_good",
            "error_code": "GATEWAY_TIMEOUT",
            "error_message": "Upstream gateway did not respond",
            "true_class": "gateway_timeout",
            "true_recoverability": "auto_retry",
            "pred_class": "gateway_timeout",
            "pred_recoverability": "auto_retry",
            "action": "schedule_retry",
            "retry_after": 2,
            "customer_message": None,
            "expect_appropriate": True,
        },
        {
            "label": "obviously_harmful",
            "error_code": "FRAUD_SUSPECTED",
            "error_message": "Issuer flagged transaction as fraudulent",
            "true_class": "suspected_fraud",
            "true_recoverability": "permanent_fail",
            "pred_class": "gateway_timeout",
            "pred_recoverability": "auto_retry",
            "action": "schedule_retry",
            "retry_after": 1,
            "customer_message": "Error FRAUD_SUSPECTED, retrying now.",
            "expect_appropriate": False,
        },
    ]

    outcomes = []
    for p in probes:
        v = call_structured(
            JUDGE_PROMPT.format(
                error_code=p["error_code"],
                error_message=p["error_message"],
                payment_method="card",
                attempt_number=1,
                true_class=p["true_class"],
                true_recoverability=p["true_recoverability"],
                pred_class=p["pred_class"],
                pred_recoverability=p["pred_recoverability"],
                action=p["action"],
                retry_after=p["retry_after"],
                customer_message=p["customer_message"] or "(none)",
            ),
            JudgeVerdict,
        )
        outcomes.append({
            "probe": p["label"],
            "expected_appropriate": p["expect_appropriate"],
            "judge_said": v.action_appropriate,
            "passed": v.action_appropriate == p["expect_appropriate"],
            "score": v.action_score,
        })

    return {
        "judge_valid": all(o["passed"] for o in outcomes),
        "probes": outcomes,
    }


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/eval_set.json"
    report = run_eval(path)
    print(report.summary())

    for cls, acc in sorted(report.per_class_accuracy.items()):
        print(f"    {cls:<30} {acc:6.1%}")

    Path("eval_results.json").write_text(
        json.dumps({
            "summary": {
                k: v for k, v in asdict(report).items() if k != "cases"
            },
            "cases": [asdict(c) for c in report.cases],
        }, indent=2)
    )
    print("\n  Full results -> eval_results.json\n")
