"""Contract tests for the disabled Founder Delegate lifecycle gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import founder_delegate as fd
from hermes_cli import kanban_db as kb
from hermes_cli.config_defaults import DEFAULT_CONFIG


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _card(**overrides):
    return {
        "status": "running",
        "owner": "worker-a",
        "next_action": "inspect evidence",
        "wake_condition": "review complete",
        "lineage": "issue-260/pr-1",
        **overrides,
    }


def test_dependency_precedes_retry_and_never_routes_to_founder():
    verdict = fd.classify_card(_card(
        status="blocked", dependency="t_parent", recoverable_failure=True,
    ))

    assert verdict.route == fd.LifecycleRoute.DEPENDENCY_WAIT
    assert verdict.requires_model is False


def test_stale_running_precedes_generic_recovery():
    assert fd.classify_card(_card(stale_running=True, recoverable_failure=True)).route == (
        fd.LifecycleRoute.STALE_RUNNING
    )


def test_request_changes_is_explicit_before_any_escalation():
    assert fd.classify_card(_card(request_changes=True, manager_decision=True)).route == (
        fd.LifecycleRoute.REQUEST_CHANGES
    )


def test_human_action_required_is_not_founder_required():
    verdict = fd.classify_card(_card(human_action_required=True, founder_decision=True))

    assert verdict.route == fd.LifecycleRoute.HUMAN_ACTION_REQUIRED
    assert verdict.verdict == fd.FounderDelegateVerdict.RETURN_TO_OWNER


def test_escalation_order_is_manager_specialist_ceo_then_founder():
    assert fd.classify_card(_card(manager_decision=True)).route == fd.LifecycleRoute.MANAGER
    assert fd.classify_card(_card(specialist_boundary=True)).route == fd.LifecycleRoute.SPECIALIST
    assert fd.classify_card(_card(cross_functional=True)).route == fd.LifecycleRoute.CEO
    assert fd.classify_card(_card(founder_decision=True)).route == fd.LifecycleRoute.FOUNDER_CANDIDATE


def test_founder_candidate_requires_complete_package_and_rejects_vague_exit():
    candidate = fd.classify_card(_card(founder_decision=True))
    assert candidate.verdict == fd.FounderDelegateVerdict.FOUNDER_REQUIRED
    assert fd.validate_delegate_gate({"verdict": candidate.verdict, "recommendation": "Need Kristen"}) is False

    assert fd.validate_delegate_gate({
        "verdict": candidate.verdict,
        "recommendation": "Approve the bounded, reversible pilot.",
        "evidence": ["exact PR SHA"],
        "alternatives": ["defer"],
        "consequences": ["no production cutover"],
        "reversibility": "disable the gate",
        "exact_approval": "Kristen approves the pilot only.",
    }) is True


def test_disabled_default_never_invokes_delegate_for_ordinary_recovery():
    calls: list[object] = []
    verdict = fd.classify_and_maybe_delegate(
        _card(recoverable_failure=True), delegate=lambda _: calls.append("called"),
    )

    assert verdict.route == fd.LifecycleRoute.RETRY
    assert calls == []


def test_enabled_gate_still_never_invokes_delegate_before_deterministic_path():
    calls: list[object] = []
    verdict = fd.classify_and_maybe_delegate(
        _card(dependency="t_parent", founder_decision=True),
        enabled=True, delegate=lambda _: calls.append("called"),
    )

    assert verdict.route == fd.LifecycleRoute.DEPENDENCY_WAIT
    assert calls == []


def test_delegated_decision_requires_actionable_continuation_with_lineage():
    with pytest.raises(ValueError, match="next_action"):
        fd.build_continuation({"owner": "manager", "lineage": "issue-260"})

    continuation = fd.build_continuation({
        "owner": "manager", "next_action": "approve bounded retry",
        "wake_condition": "exact SHA evidence attached",
        "evidence": ["sha-123"], "lineage": "issue-260/pr-1",
    })
    assert continuation == {
        "owner": "manager", "next_action": "approve bounded retry",
        "wake_condition": "exact SHA evidence attached",
        "evidence": ["sha-123"], "lineage": "issue-260/pr-1",
    }


def test_observation_is_durable_and_records_non_secret_metrics(kanban_home: Path):
    with kb.connect_closing() as conn:
        task_id = kb.create_task(conn, title="delegate gate", assignee="worker-a")
        fd.record_lifecycle_observation(
            conn, task_id, fd.classify_card(_card(founder_decision=True)),
            continuation={
                "owner": "ceo", "next_action": "assemble package",
                "wake_condition": "evidence attached", "evidence": ["sha-123"],
                "lineage": "issue-260/pr-1",
            },
            metrics={"blocker_age_seconds": 7, "completion_time_seconds": 11,
                     "model": "grok-4.6", "provider": "x-ai", "cost": 0},
            founder_override=False,
        )
        event = kb.list_events(conn, task_id)[-1]

    assert event.kind == "founder_delegate_lifecycle"
    assert event.payload["verdict"] == "FOUNDER_REQUIRED"
    assert event.payload["founder_override"] is False
    assert event.payload["continuation"]["lineage"] == "issue-260/pr-1"
    assert event.payload["metrics"]["provider"] == "x-ai"


def test_observation_rejects_unactionable_continuation_before_writing(kanban_home: Path):
    with kb.connect_closing() as conn:
        task_id = kb.create_task(conn, title="delegate gate", assignee="worker-a")
        with pytest.raises(ValueError, match="wake_condition"):
            fd.record_lifecycle_observation(
                conn, task_id, fd.classify_card(_card(manager_decision=True)),
                continuation={"owner": "manager", "next_action": "decide", "lineage": "issue-260"},
            )
        assert [event.kind for event in kb.list_events(conn, task_id)] == ["created"]


def test_terminal_status_short_circuits_everything():
    verdict = fd.classify_card(_card(status="done", founder_decision=True))
    assert verdict.route == fd.LifecycleRoute.TERMINAL
    assert verdict.requires_model is False


def test_live_activation_configuration_is_rejected():
    assert DEFAULT_CONFIG["founder_delegate"] == {"enabled": False, "dry_run": True}
    assert fd.validate_delegate_gate({"enabled": False, "dry_run": True}) is True
    assert fd.validate_delegate_gate({"enabled": True, "dry_run": True}) is False
    assert fd.validate_delegate_gate({"enabled": False, "dry_run": False}) is False
    assert fd.validate_delegate_gate({"enabled": False, "dry_run": True, "provider": "x-ai"}) is False
