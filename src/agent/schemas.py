"""
Pydantic schemas and the failure taxonomy for the Payment Failure Triage Agent.

Design note: the taxonomy is deliberately small (10 classes) and mutually
exclusive. A tight, well-defined label space is what makes classification
measurable — a sprawling taxonomy produces judge disagreement and unreliable
accuracy numbers.
"""

from enum import Enum
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, ConfigDict


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

class FailureClass(str, Enum):
    """Root-cause category for a failed payment attempt."""

    INSUFFICIENT_FUNDS = "insufficient_funds"
    CARD_EXPIRED = "card_expired"
    AUTHENTICATION_FAILED = "authentication_failed"      # 3DS / OTP failure
    ISSUER_DECLINED = "issuer_declined"                  # bank risk decline
    SUSPECTED_FRAUD = "suspected_fraud"
    GATEWAY_TIMEOUT = "gateway_timeout"
    NETWORK_ERROR = "network_error"
    INVALID_PAYMENT_DETAILS = "invalid_payment_details"
    LIMIT_EXCEEDED = "limit_exceeded"                    # per-txn / daily cap
    MERCHANT_MISCONFIGURATION = "merchant_misconfiguration"


class Recoverability(str, Enum):
    """How (and whether) this failure can be recovered."""

    AUTO_RETRY = "auto_retry"                    # transient; retry immediately
    RETRY_WITH_BACKOFF = "retry_with_backoff"    # transient; wait then retry
    CUSTOMER_ACTION = "customer_action"          # needs the payer to do something
    MERCHANT_ACTION = "merchant_action"          # needs merchant config fix
    PERMANENT_FAIL = "permanent_fail"            # do not retry


class ActionType(str, Enum):
    """Concrete next step the system should take."""

    SCHEDULE_RETRY = "schedule_retry"
    PROMPT_REAUTH = "prompt_reauth"
    REQUEST_NEW_METHOD = "request_new_method"
    NOTIFY_CUSTOMER = "notify_customer"
    ALERT_MERCHANT = "alert_merchant"
    FLAG_FOR_REVIEW = "flag_for_review"
    ABANDON = "abandon"


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

class TransactionContext(BaseModel):
    """A failed payment attempt as it arrives from the gateway."""

    transaction_id: str
    error_code: str = Field(..., description="Raw gateway error code")
    error_message: str = Field(..., description="Raw gateway error message")
    amount: float
    currency: str = "INR"
    payment_method: Literal["card", "upi", "netbanking", "wallet", "emi"]
    attempt_number: int = Field(1, ge=1, description="Which retry attempt this is")
    minutes_since_first_attempt: int = 0
    customer_id: Optional[str] = None
    issuer: Optional[str] = None


# ---------------------------------------------------------------------------
# Node outputs (structured — each node returns a validated object)
# ---------------------------------------------------------------------------

class Classification(BaseModel):
    failure_class: FailureClass
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(..., description="Why this class was chosen")


class RecoverabilityAssessment(BaseModel):
    recoverability: Recoverability
    is_retryable: bool
    max_retries: int = Field(0, ge=0, le=5)
    reasoning: str


class Recommendation(BaseModel):
    action: ActionType
    retry_after_minutes: Optional[int] = None
    customer_message: Optional[str] = Field(
        None, description="Plain-language message to show the payer, if any"
    )
    merchant_note: Optional[str] = Field(
        None, description="Internal note for the merchant, if any"
    )
    reasoning: str


class TriageResult(BaseModel):
    """The complete triage decision for one transaction."""

    transaction_id: str
    classification: Classification
    assessment: RecoverabilityAssessment
    recommendation: Recommendation
    trace: List[str] = Field(default_factory=list, description="Node execution trace")
    tool_calls: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# LangGraph state
# ---------------------------------------------------------------------------

class TriageState(BaseModel):
    """Shared state passed between LangGraph nodes."""

    txn: TransactionContext
    classification: Optional[Classification] = None
    assessment: Optional[RecoverabilityAssessment] = None
    recommendation: Optional[Recommendation] = None
    trace: List[str] = Field(default_factory=list)
    tool_calls: List[str] = Field(default_factory=list)
    error: Optional[str] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)
