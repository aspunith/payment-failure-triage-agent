"""
Mock downstream tools.

These stand in for real systems (retry scheduler, notification service, merchant
alerting). They return structured confirmation strings so tool dispatch is
visible in the trace — the demo shows the agent *acting*, not just advising.
"""

from datetime import datetime, timedelta, timezone


def schedule_retry(transaction_id: str, delay_minutes: int) -> str:
    """Queue a retry attempt."""
    run_at = datetime.now(timezone.utc) + timedelta(minutes=delay_minutes)
    return (
        f"schedule_retry(txn={transaction_id}, delay={delay_minutes}m, "
        f"run_at={run_at.isoformat(timespec='seconds')}Z) -> queued"
    )


def notify_customer(transaction_id: str, message: str) -> str:
    """Send a message to the payer."""
    preview = (message[:60] + "...") if len(message) > 60 else message
    return f'notify_customer(txn={transaction_id}, msg="{preview}") -> sent'


def alert_merchant(transaction_id: str, note: str) -> str:
    """Raise an alert on the merchant dashboard."""
    preview = (note[:60] + "...") if len(note) > 60 else note
    return f'alert_merchant(txn={transaction_id}, note="{preview}") -> raised'
