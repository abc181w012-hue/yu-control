"""Acceptance tests for YU-PERF-3.1 Gate 1 v1.2:
- Sole Rust desktop input authority & disconnect Fail-Closed
- P0 preemption, revision fencing & broadcast cancel
- P4/P5 background foreground-yield, aging anti-starvation & JEPA hard freeze
- Full 8-stage Trace with session_id/task_id/parent_span_id/cancel_reason/failure_reason/stage_duration_ms & PII scrubbing
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time

from skydive_agent.actions.windows_executor import WindowsExecutor
from skydive_agent.agent.scheduler import (
    TRACE_STAGES,
    PriorityClass,
    PriorityScheduler,
)
from skydive_agent.types import ActionCommand, ActionResult


def test_windows_executor_enforces_rust_authority_and_disconnect_fail_closed() -> None:
    async def _run() -> None:
        cmd = ActionCommand(verb="click", args={"x": 500, "y": 300}, raw="click 500 300")

        # 1. No Rust bridge attached -> MUST fail-closed (never bypass via direct SendInput)
        ex_no_bridge = WindowsExecutor()
        res_blocked = await ex_no_bridge.execute(cmd, None)
        assert res_blocked.ok is False
        assert "rust_authority_disconnected" in (res_blocked.error or "")

        # 2. Connected Rust bridge -> delegates cleanly
        calls: list[str] = []

        async def _ok_bridge(c: ActionCommand, _f) -> ActionResult:
            calls.append(c.raw)
            return ActionResult(command=c, ok=True, elapsed_ms=1.2)

        ex_ok = WindowsExecutor(rust_bridge=_ok_bridge)
        res_ok = await ex_ok.execute(cmd, None)
        assert res_ok.ok is True
        assert calls == ["click 500 300"]

        # 3. Bridge disconnects/raises -> marks authority disconnected & fails closed
        async def _broken_bridge(c: ActionCommand, _f) -> ActionResult:
            raise ConnectionError("ws broken")

        ex_drop = WindowsExecutor(rust_bridge=_broken_bridge)
        res_drop = await ex_drop.execute(cmd, None)
        assert res_drop.ok is False
        assert ex_drop.authority_connected is False
        assert "rust_authority_bridge_error" in (res_drop.error or "")

        # Subsequent call stays Fail-Closed without re-invoking broken bridge
        res_after = await ex_drop.execute(cmd, None)
        assert res_after.ok is False
        assert "rust_authority_disconnected" in (res_after.error or "")

    asyncio.run(_run())


def test_p0_preemption_revision_fencing_and_cancel_broadcast(tmp_path: Path) -> None:
    sched = PriorityScheduler(session_id="sess_g1", trace_path=tmp_path / "trace.jsonl")
    cancelled_events: list[tuple[str, int]] = []
    sched.register_cancel_listener(lambda reason, rev: cancelled_events.append((reason, rev)))

    env1 = sched.begin_foreground_task(goal="打开记事本", source="voice")
    assert sched.is_revision_current(env1.revision)

    # P0 stop immediately bumps revision & broadcasts cancellation
    new_rev, cancel_ms = sched.trigger_p0_cancel(reason="user_esc", task_id=env1.task_id, trace_id=env1.trace_id)
    assert new_rev > env1.revision
    assert not sched.is_revision_current(env1.revision)  # late old-revision action rejected
    assert cancelled_events == [("user_esc", new_rev)]
    assert cancel_ms < 50.0


def test_background_yield_aging_anti_starvation_and_jepa_hard_freeze(tmp_path: Path) -> None:
    async def _run() -> None:
        sched = PriorityScheduler(session_id="sess_bg", trace_path=tmp_path / "trace.jsonl", jepa_training_frozen=True)

        # Formal JEPA training MUST be frozen until Gate 4 acceptance
        ok_jepa, msg_jepa = sched.enqueue_background(
            job_id="jepa_train_1",
            priority=PriorityClass.P5_LEARNING_INDEX,
            fn=lambda: asyncio.sleep(0),
            is_jepa_training=True,
        )
        assert ok_jepa is False
        assert msg_jepa == "FROZEN_UNTIL_GATE4"

        ran: list[str] = []

        async def _mk(name: str) -> str:
            ran.append(name)
            return name

        # Enqueue an old P5 job and a fresh P4 job; while foreground is active, neither may run
        sched.begin_foreground_task(goal="active fg", source="ws_text")
        sched.enqueue_background(job_id="p5_old", priority=PriorityClass.P5_LEARNING_INDEX, fn=lambda: _mk("p5_old"), aging_interval_s=10.0)
        sched._bg_queue[0].enqueued_at = time.monotonic() - 120.0  # aged heavily
        sched.enqueue_background(job_id="p4_new", priority=PriorityClass.P4_BG_PLANNING, fn=lambda: _mk("p4_new"), aging_interval_s=30.0)

        # Foreground active -> background yields completely
        jid_busy, _ = await sched.drain_one_background()
        assert jid_busy is None and ran == []

        # Foreground becomes idle -> background jobs drain without starvation
        sched.mark_foreground_active(False)
        jid1, _ = await sched.drain_one_background()
        jid2, _ = await sched.drain_one_background()
        assert {jid1, jid2} == {"p4_new", "p5_old"}

    asyncio.run(_run())


def test_full_8_stage_trace_schema_lineage_durations_and_pii_scrubbing(tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.jsonl"
    sched = PriorityScheduler(session_id="sess_tr", trace_path=trace_file)
    env = sched.begin_foreground_task(goal="切到浏览器", source="voice")

    parent_id = ""
    t_task0 = env.created_monotonic_ms
    for idx, st in enumerate(TRACE_STAGES):
        s0 = t_task0 + idx * 5.0
        s1 = s0 + 3.5
        sp = sched.trace.record(
            trace_id=env.trace_id,
            session_id="sess_tr",
            task_id=env.task_id,
            revision=env.revision,
            priority=PriorityClass.P3_ACTIVE_EXEC,
            stage=st,
            stage_start_ms=s0,
            stage_end_ms=s1,
            task_start_ms=t_task0,
            parent_span_id=parent_id,
            action_id="act_1" if idx >= 4 else "",
            input_state="Clean",
            cancel_reason="",
            failure_reason="",
            verification_status="Verified" if st == "verifier_done" else "",
            metadata={
                "route": "local_fast_lane",
                "api_key": "LEAK_ME_NOT",
                "password": "SECRET",
                "raw_jpeg_b64": "PIXELS",
                "clipboard_text": "PRIVATE",
            },
        )
        parent_id = sp["span_id"]

    lines = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 8
    assert [ln["stage"] for ln in lines] == list(TRACE_STAGES)
    for idx, ln in enumerate(lines):
        assert ln["session_id"] == "sess_tr"
        assert ln["task_id"] == env.task_id
        assert ln["trace_id"] == env.trace_id
        assert ln["revision"] == env.revision
        assert ln["stage_duration_ms"] == 3.5
        assert ln["task_elapsed_ms"] >= 0.0
        assert "cancel_reason" in ln and "failure_reason" in ln
        if idx > 0:
            assert ln["parent_span_id"] == lines[idx - 1]["span_id"]
        assert ln["metadata"] == {"route": "local_fast_lane"}


def test_stage_b_circuit_breaker_blocks_legacy_sendinput_and_preserves_non_input_helpers(monkeypatch) -> None:
    import pytest
    from skydive_agent.actions import windows_executor as we
    from skydive_agent.types import ScreenFrame

    monkeypatch.setattr(we.sys, "platform", "win32")
    click_cmd = ActionCommand(verb="click", args={"x": 120, "y": 80}, raw="click 120 80")

    # 1. Constructor rejects rust_authority_only=False
    with pytest.raises(ValueError, match="rust_authority_only=False"):
        WindowsExecutor(rust_authority_only=False)

    # 2. Runtime attribute mutation cannot disable Rust authority
    ex_disc = WindowsExecutor()
    with pytest.raises(ValueError, match="cannot be disabled"):
        ex_disc.rust_authority_only = False
    object.__setattr__(ex_disc, "_rust_authority_only", False)
    assert ex_disc.rust_authority_only is True
    res_disc = asyncio.run(ex_disc.execute(click_cmd, None))
    assert res_disc.ok is False
    assert res_disc.error and "rust_authority_disconnected" in res_disc.error

    # 3. Legacy Python input private entries are circuit-broken
    with pytest.raises(RuntimeError, match="Stage B"):
        ex_disc._send_inputs([])
    with pytest.raises(RuntimeError, match="Stage B"):
        ex_disc._exec_win32_sync(click_cmd, None)
    with pytest.raises(RuntimeError, match="Stage B"):
        ex_disc._move_abs(10, 20)
    with pytest.raises(RuntimeError, match="Stage B"):
        ex_disc._paste_text_via_clipboard("你好\n世界")

    # 4. Normal rust_bridge path remains functional
    bridge_calls: list[ActionCommand] = []

    async def _mock_bridge(cmd: ActionCommand, _frame: object) -> ActionResult:
        bridge_calls.append(cmd)
        return ActionResult(command=cmd, ok=True, elapsed_ms=0.2)

    ex_ok = WindowsExecutor(rust_bridge=_mock_bridge)
    res_ok = asyncio.run(ex_ok.execute(click_cmd, None))
    assert res_ok.ok is True
    assert bridge_calls == [click_cmd]

    # 5. Non-input helper APIs remain intact and compatible
    assert we.should_use_clipboard_paste("你好\n世界") is True
    assert we.should_use_clipboard_paste("240-65") is False
    frame = ScreenFrame(jpeg_bytes=b"", width=1280, height=720)
    assert we.map_windows_coords(640, 360, frame=frame, primary_bounds=(0, 0, 1280, 720)) == (640, 360)
    assert we.resolve_windows_vk("ctrl", in_combo=True) == 0x11
    assert "记事本" in we.WINDOWS_APP_ALIASES
    assert callable(we.capture_windows_screen)
    assert callable(we.enable_windows_dpi_awareness)
    assert callable(we.get_windows_primary_bounds)
    assert callable(we.check_windows_uipi_target)
    assert callable(we.list_windows_monitors)


def test_batch1_concurrent_revision_and_generation_fence_zero_stale_dispatch(tmp_path: Path) -> None:
    """Batch 1 v1.1 regression: concurrent P0 preemption / revision bumping guarantees 0 stale dispatch."""
    sched = PriorityScheduler(session_id="sess_batch1", trace_path=tmp_path / "batch1_trace.jsonl")
    stale_dispatches = 0
    executed_revisions: list[int] = []
    env1 = sched.begin_foreground_task(goal="打开记事本", source="voice")
    old_rev = env1.revision

    async def _run() -> None:
        nonlocal stale_dispatches

        async def _late_worker(captured_rev: int) -> str:
            await asyncio.sleep(0.02)
            if not sched.is_revision_current(captured_rev):
                return "rejected_stale"
            executed_revisions.append(captured_rev)
            return "executed"

        late_tasks = [asyncio.create_task(_late_worker(old_rev)) for _ in range(8)]
        await asyncio.sleep(0.005)
        new_rev, _cancel_ms = sched.trigger_p0_cancel(
            reason="human_takeover_or_revoke",
            task_id=env1.task_id,
            trace_id=env1.trace_id,
        )
        assert new_rev > old_rev
        results = await asyncio.gather(*late_tasks)
        for r in results:
            if r == "executed":
                stale_dispatches += 1

        # Fresh task after preemption succeeds cleanly
        env2 = sched.begin_foreground_task(goal="好的，打开浏览器", source="voice")
        assert sched.is_revision_current(env2.revision)
        res2 = await _late_worker(env2.revision)
        assert res2 == "executed"

    asyncio.run(_run())
    assert stale_dispatches == 0
    assert old_rev not in executed_revisions
