"""Unit tests for LL-0.9 Phase 5 P1: Unified Rust/Python execution contract."""
from __future__ import annotations

import json

from skydive_agent.contract import (
    CONTRACT_VERSION,
    ActionEnvelope,
    ActionSource,
    CancellationSemantics,
    ContractVerificationResult,
    ErrorCode,
    RetryPolicy,
    RiskLevel,
    TaskState,
    TraceEvent,
    VerificationStatus,
)


def test_action_envelope_validation_and_wire_roundtrip() -> None:
    env = ActionEnvelope(
        action_id="act-1",
        task_id="task-42",
        revision=3,
        kind="switch_window",
        target="Chrome",
        parameters={"mru": False},
        precondition={"window_visible": True},
        postcondition={"foreground_match": True},
        risk=RiskLevel.LOW.value,
        timeout_ms=1500,
        idempotency_key="sw-chrome-3",
        source=ActionSource.LOCAL.value,
    )
    ok, reason = env.validate()
    assert ok and reason == "ok"

    wire = json.dumps(env.to_wire_dict(), ensure_ascii=False)
    restored = ActionEnvelope.from_wire_dict(json.loads(wire))
    assert restored == env
    assert restored.contract_version == CONTRACT_VERSION

    # High-risk action without approval_token MUST fail validation
    high_no_tok = ActionEnvelope(
        action_id="act-2",
        task_id="task-42",
        revision=3,
        kind="hotkey",
        target="alt+f4",
        risk=RiskLevel.HIGH.value,
        source=ActionSource.PLANNER.value,
    )
    ok_h, reason_h = high_no_tok.validate()
    assert not ok_h and "approval_token" in reason_h

    # High-risk action WITH explicit approval_token passes schema validation
    high_no_tok.approval_token = "approved-by-user-1"
    assert high_no_tok.validate() == (True, "ok")


def test_task_state_retry_policy_cancellation_and_safe_trace_schema() -> None:
    assert TaskState.EXECUTING.value == "Executing"
    assert VerificationStatus.SENT_NOT_VERIFIED.value == "SentNotVerified"

    ver = ContractVerificationResult(
        status=VerificationStatus.VERIFIED.value,
        detail="HWND matched",
        elapsed_ms=12.4,
    )
    assert ver.to_wire_dict()["status"] == "Verified"

    cancel = CancellationSemantics(
        reason="user_stop",
        superseded_revision=4,
        new_revision=5,
    )
    assert cancel.release_modifiers is True and cancel.drop_stale_queue is True

    policy = RetryPolicy(max_retries=2, backoff_ms=100)
    assert policy.should_retry(ErrorCode.NETWORK_TRANSIENT.value, 0) is True
    assert policy.should_retry(ErrorCode.SAFETY_BLOCKED.value, 0) is False
    assert policy.should_retry(ErrorCode.MODEL_TIMEOUT.value, 2) is False

    # TraceEvent strips sensitive keys (jpeg/image/token/password) automatically
    tr = TraceEvent(
        trace_id="tr-9",
        task_id="task-42",
        revision=3,
        stage="verification_done",
        elapsed_ms=88.5,
        route="local_fast_lane",
        verification_status=VerificationStatus.VERIFIED.value,
        metadata={"uia_cache_hit": True, "raw_jpeg_b64": "SENSITIVE", "api_token": "SECRET"},
    )
    wire = tr.to_wire_dict()
    assert wire["metadata"] == {"uia_cache_hit": True}
    assert "raw_jpeg_b64" not in wire["metadata"]
    assert "api_token" not in wire["metadata"]
