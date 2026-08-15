"""Deterministic, disabled-by-default Founder Delegate lifecycle gate.

This module is intentionally transport- and model-agnostic.  It classifies
Kanban lifecycle facts before any LLM route can be considered, builds only
fully actionable continuations, and writes compact audit observations through
the existing Kanban event log.  It neither selects a provider nor invokes a
model by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping, Optional


class FounderDelegateVerdict(str, Enum):
    RETURN_TO_OWNER = "RETURN_TO_OWNER"
    DELEGATED_DECISION = "DELEGATED_DECISION"
    BOUNDARY_REVIEW = "BOUNDARY_REVIEW"
    FOUNDER_REQUIRED = "FOUNDER_REQUIRED"


class LifecycleRoute(str, Enum):
    TERMINAL = "TERMINAL"
    DETERMINISTIC_RECOVERY = "DETERMINISTIC_RECOVERY"
    DEPENDENCY_WAIT = "DEPENDENCY_WAIT"
    STALE_RUNNING = "STALE_RUNNING"
    REQUEST_CHANGES = "REQUEST_CHANGES"
    HUMAN_ACTION_REQUIRED = "HUMAN_ACTION_REQUIRED"
    RETRY = "RETRY"
    MANAGER = "MANAGER"
    SPECIALIST = "SPECIALIST"
    CEO = "CEO"
    FOUNDER_CANDIDATE = "FOUNDER_CANDIDATE"
    EMERGENCY_FOUNDER_ALERT = "EMERGENCY_FOUNDER_ALERT"


@dataclass(frozen=True)
class LifecycleVerdict:
    route: LifecycleRoute
    verdict: FounderDelegateVerdict
    requires_model: bool = False


_TERMINAL = frozenset({"done", "archived"})
_CONTINUATION_FIELDS = ("owner", "next_action", "wake_condition", "evidence", "lineage")


def classify_card(card: Mapping[str, Any]) -> LifecycleVerdict:
    """Classify one lifecycle payload without provider or model side effects.

    Precedence is deliberately safety-first: terminal/dependency/recovery and
    explicit human action remain deterministic and cannot be bypassed by a
    later manager, CEO, or Founder signal.
    """
    status = str(card.get("status") or "").lower()
    if status in _TERMINAL:
        return LifecycleVerdict(LifecycleRoute.TERMINAL, FounderDelegateVerdict.RETURN_TO_OWNER)
    if card.get("security_compromise"):
        return LifecycleVerdict(
            LifecycleRoute.EMERGENCY_FOUNDER_ALERT,
            FounderDelegateVerdict.FOUNDER_REQUIRED,
        )
    if card.get("dependency"):
        return LifecycleVerdict(LifecycleRoute.DEPENDENCY_WAIT, FounderDelegateVerdict.RETURN_TO_OWNER)
    if card.get("stale_running"):
        return LifecycleVerdict(LifecycleRoute.STALE_RUNNING, FounderDelegateVerdict.RETURN_TO_OWNER)
    if card.get("request_changes"):
        return LifecycleVerdict(LifecycleRoute.REQUEST_CHANGES, FounderDelegateVerdict.RETURN_TO_OWNER)
    if card.get("human_action_required"):
        return LifecycleVerdict(LifecycleRoute.HUMAN_ACTION_REQUIRED, FounderDelegateVerdict.RETURN_TO_OWNER)
    if card.get("recoverable_failure") or card.get("failure"):
        return LifecycleVerdict(LifecycleRoute.RETRY, FounderDelegateVerdict.RETURN_TO_OWNER)
    if card.get("manager_decision"):
        return LifecycleVerdict(LifecycleRoute.MANAGER, FounderDelegateVerdict.DELEGATED_DECISION)
    if card.get("specialist_boundary"):
        return LifecycleVerdict(LifecycleRoute.SPECIALIST, FounderDelegateVerdict.BOUNDARY_REVIEW)
    if card.get("cross_functional"):
        return LifecycleVerdict(LifecycleRoute.CEO, FounderDelegateVerdict.BOUNDARY_REVIEW)
    if card.get("founder_decision"):
        return LifecycleVerdict(
            LifecycleRoute.FOUNDER_CANDIDATE,
            FounderDelegateVerdict.FOUNDER_REQUIRED,
            requires_model=True,
        )
    return LifecycleVerdict(LifecycleRoute.DETERMINISTIC_RECOVERY, FounderDelegateVerdict.RETURN_TO_OWNER)


def validate_delegate_gate(package: Mapping[str, Any]) -> bool:
    """Validate a non-activating config or a complete Founder decision package."""
    if "enabled" in package or "dry_run" in package:
        # Any model/provider/credential routing belongs outside this gate.  The
        # only valid configuration is its disabled dry-run default.
        return (
            package.get("enabled") is False
            and package.get("dry_run") is True
            and not any(package.get(key) for key in ("api_key", "provider", "model"))
        )
    if package.get("verdict") != FounderDelegateVerdict.FOUNDER_REQUIRED:
        return package.get("verdict") in {
            FounderDelegateVerdict.RETURN_TO_OWNER,
            FounderDelegateVerdict.DELEGATED_DECISION,
            FounderDelegateVerdict.BOUNDARY_REVIEW,
        }
    required = (
        "recommendation", "evidence", "alternatives", "consequences",
        "reversibility", "exact_approval",
    )
    return all(package.get(key) not in (None, "", []) for key in required) and (
        str(package.get("recommendation")).strip().lower() != "need kristen"
    )


def build_continuation(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a durable DELEGATED_DECISION continuation or fail closed."""
    continuation: dict[str, Any] = {}
    for field in _CONTINUATION_FIELDS:
        value = payload.get(field)
        if value in (None, "", []):
            raise ValueError(f"{field} is required for a delegated continuation")
        continuation[field] = value
    return continuation


def classify_and_maybe_delegate(
    card: Mapping[str, Any],
    *,
    enabled: bool = False,
    delegate: Optional[Callable[[LifecycleVerdict], Any]] = None,
) -> LifecycleVerdict:
    """Run deterministic classification before an explicitly enabled callback.

    The default is disabled.  Even when explicitly enabled, only a genuine
    Founder candidate may call the supplied callback; recovery paths never do.
    The callback is injected by an authorized integration and this module never
    knows a provider, model, credential, scheduler, or controller.
    """
    verdict = classify_card(card)
    if enabled and verdict.route is LifecycleRoute.FOUNDER_CANDIDATE and delegate:
        delegate(verdict)
    return verdict


def record_lifecycle_observation(
    conn: Any,
    task_id: str,
    verdict: LifecycleVerdict,
    *,
    continuation: Optional[Mapping[str, Any]] = None,
    metrics: Optional[Mapping[str, Any]] = None,
    founder_override: bool = False,
) -> None:
    """Append a bounded audit event using Kanban's existing durable event log."""
    from hermes_cli import kanban_db as kb

    payload: dict[str, Any] = {
        "route": verdict.route.value,
        "verdict": verdict.verdict.value,
        "requires_model": verdict.requires_model,
        "founder_override": bool(founder_override),
    }
    if continuation is not None:
        payload["continuation"] = build_continuation(continuation)
    if metrics:
        allowed_metrics = (
            "blocker_age_seconds", "completion_time_seconds", "model", "provider", "cost",
        )
        payload["metrics"] = {
            key: metrics[key] for key in allowed_metrics if key in metrics and metrics[key] is not None
        }
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, "founder_delegate_lifecycle", payload)
