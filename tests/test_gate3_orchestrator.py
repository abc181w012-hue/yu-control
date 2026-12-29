"""Gate 3 acceptance tests: Immutable Plan-Approval Binding, Strict Model Schema Validation,
Write-Resource Locking vs Read-Only Concurrency, Task State Machine, ModelRouter, and Runtime wiring.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
import pytest

from skydive_agent.agent.orchestrator import (
    ExecutionPlan,
    ModelRouter,
    ModelTier,
    PlanStep,
    ResourceLockManager,
    TaskOrchestrator,
    TaskState,
    validate_model_action_payload,
    verify_plan_approval,
)
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore


def test_immutable_plan_digest_rejects_tamper_cross_session_expiry_and_missing_approval() -> None:
    step = PlanStep(step_id="s1", action_type="click", target_resource="hwnd:1001", params={"x": 100, "y": 200})
    plan = ExecutionPlan.create(
        session_id="sess-A",
        target_identity="hwnd:1001:CalculatorApp.exe",
        capability_set=("desktop.click",),
        risk_level="T2",
        steps=(step,),
        ttl_ms=5_000.0,
        approval_id="appr-001",
        now_ms=10_000.0,
    )

    # 1. Valid approval within TTL and matching session
    assert verify_plan_approval(plan, current_session_id="sess-A", now_ms=12_000.0).approved is True

    # 2. Mutating step params invalidates plan_digest -> reapproval required
    tampered = replace(plan, steps=(replace(step, params={"x": 999, "y": 200}),))
    chk_tamper = verify_plan_approval(tampered, current_session_id="sess-A", now_ms=12_000.0)
    assert chk_tamper.approved is False and "plan_digest_mismatch" in chk_tamper.reason

    # 3. Cross-session replay rejected
    chk_sess = verify_plan_approval(plan, current_session_id="sess-B", now_ms=12_000.0)
    assert chk_sess.approved is False and "session_mismatch" in chk_sess.reason

    # 4. Expired approval rejected
    chk_exp = verify_plan_approval(plan, current_session_id="sess-A", now_ms=16_000.0)
    assert chk_exp.approved is False and "expired" in chk_exp.reason

    # 5. Missing approval_id for T2/T3 rejected; T4 always forbidden
    no_appr = ExecutionPlan.create(
        session_id="sess-A",
        target_identity="hwnd:1001",
        capability_set=("desktop.click",),
        risk_level="T3",
        steps=(step,),
        approval_id="",
        now_ms=10_000.0,
    )
    assert verify_plan_approval(no_appr, current_session_id="sess-A", now_ms=11_000.0).approved is False

    t4 = ExecutionPlan.create(
        session_id="sess-A",
        target_identity="hwnd:1001",
        capability_set=("desktop.click",),
        risk_level="T4",
        steps=(step,),
        approval_id="appr-x",
        now_ms=10_000.0,
    )
    assert verify_plan_approval(t4, current_session_id="sess-A", now_ms=11_000.0).approved is False


def test_strict_model_schema_rejects_duplicate_keys_unknown_fields_and_oversize() -> None:
    valid = validate_model_action_payload('{"action":"click","args":{"x":10,"y":20},"confidence":0.9}')
    assert valid["action"] == "click"

    # Duplicate JSON key rejected
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        validate_model_action_payload('{"action":"click","action":"delete","args":{}}')

    # Unknown field rejected
    with pytest.raises(ValueError, match="Unknown fields"):
        validate_model_action_payload('{"action":"click","args":{},"bypass_safety":true}')

    # Oversize payload rejected
    with pytest.raises(ValueError, match="max_bytes"):
        validate_model_action_payload('{"action":"type","args":{"text":"' + ("A" * 2048) + '"}}', max_bytes=256)


def test_resource_lock_serializes_writes_and_allows_concurrent_reads() -> None:
    async def _scenario() -> None:
        mgr = ResourceLockManager()
        active_reads = 0
        max_concurrent_reads = 0
        active_writes = 0
        max_concurrent_writes = 0

        async def _reader() -> None:
            nonlocal active_reads, max_concurrent_reads
            async with mgr.acquire("hwnd:1001", read_only=True):
                active_reads += 1
                max_concurrent_reads = max(max_concurrent_reads, active_reads)
                await asyncio.sleep(0.02)
                active_reads -= 1

        async def _writer() -> None:
            nonlocal active_writes, max_concurrent_writes
            async with mgr.acquire("hwnd:1001", read_only=False):
                active_writes += 1
                max_concurrent_writes = max(max_concurrent_writes, active_writes)
                await asyncio.sleep(0.015)
                active_writes -= 1

        await asyncio.gather(_reader(), _reader(), _reader())
        assert max_concurrent_reads >= 2

        await asyncio.gather(_writer(), _writer(), _writer())
        assert max_concurrent_writes == 1

    asyncio.run(_scenario())


def test_task_state_machine_transitions_and_illegal_transition_rejection() -> None:
    orch = TaskOrchestrator(session_id="sess-sm")
    assert orch.create_task("t1") == TaskState.PENDING
    assert orch.transition("t1", TaskState.WAITING_APPROVAL) == TaskState.WAITING_APPROVAL
    assert orch.transition("t1", TaskState.RUNNING) == TaskState.RUNNING
    assert orch.transition("t1", TaskState.CANCELLED) == TaskState.CANCELLED

    # Terminal state cannot transition back to RUNNING
    with pytest.raises(ValueError, match="Illegal task state transition"):
        orch.transition("t1", TaskState.RUNNING)


def test_model_router_tiers_and_budget_exhaustion() -> None:
    router = ModelRouter(default_budget_ms=10_000)
    d_local = router.route(task_kind="window_switch")
    assert d_local.tier == ModelTier.LOCAL_RULE and d_local.timeout_ms <= 500

    d_strong = router.route(task_kind="desktop_plan", complexity="multi_step_planning", remaining_budget_ms=8_000)
    assert d_strong.tier == ModelTier.STRONG_MODEL

    d_fast = router.route(task_kind="desktop_plan", complexity="multi_step_planning", remaining_budget_ms=2_000)
    assert d_fast.tier == ModelTier.FAST_MODEL and d_fast.timeout_ms == 2_000

    with pytest.raises(ValueError, match="budget exhausted"):
        router.route(task_kind="desktop_plan", remaining_budget_ms=0)


def test_runtime_orchestrator_wiring_records_plan_approval_trace(tmp_path: Path) -> None:
    class _DummyLLM:
        async def complete(self, *_a, **_kw):
            return 'done "ok"'

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        context=ContextConfig(runs_dir=str(tmp_path), persistent_desktop_memory=False, restore_recent_memory=False),
    )
    rt = SkyDiveRuntime(cfg, llm=_DummyLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="gate3-rt"))
    step = PlanStep(step_id="s1", action_type="click", target_resource="hwnd:501")
    plan = ExecutionPlan.create(
        session_id="gate3-rt",
        target_identity="hwnd:501:notepad.exe",
        capability_set=("desktop.click",),
        risk_level="T1",
        steps=(step,),
    )
    chk = rt.register_and_authorize_plan(plan, task_id="task-g3", trace_id="trace-g3")
    assert chk.approved is True
    spans = rt.scheduler.trace.recent_spans(task_id="task-g3")
    assert len(spans) == 1
    assert spans[0]["stage"] == "planner_done"
    assert spans[0]["verification_status"] == "approved"
    asyncio.run(rt.aclose())
