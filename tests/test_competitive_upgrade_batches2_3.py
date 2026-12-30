"""Regression & acceptance tests for Competitive Upgrade Batches 2 & 3:
- Panel-bound ScrollPanelVerifier with single-retarget guard
- Executed vs Verified DelayedToggleSettlement
- NestedTaskStack with mandatory Reobserve and no-raw-coordinates rule
- Local CLI BYOS read-only discovery (authority_eligible=False)
- LiveContextSnapshot TTL/topology invalidation & AsyncLiveContextDelegator
- App+Goal scoped ExperienceStore (forbids raw coordinates, pauses on unexpected)
"""
from __future__ import annotations

import pytest

from skydive_agent.agent.orchestrator import (
    AsyncLiveContextDelegator,
    LiveContextSnapshot,
    TaskOrchestrator,
    discover_local_cli_providers,
)
from skydive_agent.agent.outcome_verifier import (
    ActionExpectation,
    DelayedToggleSettlement,
    ExecutionStage,
    ObservationSnapshot,
    OutcomeVerdict,
    ScrollPanelVerifier,
)
from skydive_agent.agent.scheduler import NestedTaskStack
from skydive_agent.agent.skills_memory import ExperienceStore


def test_scroll_panel_verifier_and_single_retarget_guard() -> None:
    sv = ScrollPanelVerifier(min_pixel_delta=0.02)

    ok = sv.verify_scroll(
        panel_id="chat_list",
        before_panel_hash="h1",
        after_panel_hash="h2",
        pixel_mean_abs=0.05,
        attempt=1,
    )
    assert ok.moved is True
    assert ok.stage == ExecutionStage.VERIFIED
    assert ok.should_retarget_once is False

    miss1 = sv.verify_scroll(
        panel_id="chat_list",
        before_panel_hash="h1",
        after_panel_hash="h1",
        pixel_mean_abs=0.001,
        attempt=1,
    )
    assert miss1.moved is False
    assert miss1.stage == ExecutionStage.EXECUTED
    assert miss1.should_retarget_once is True

    miss2 = sv.verify_scroll(
        panel_id="chat_list",
        before_panel_hash="h1",
        after_panel_hash="h1",
        pixel_mean_abs=0.001,
        attempt=2,
    )
    assert miss2.moved is False
    assert miss2.should_retarget_once is False


def test_delayed_toggle_settlement_separates_executed_and_verified() -> None:
    settler = DelayedToggleSettlement()
    before = ObservationSnapshot(
        observation_id="obs_before",
        hwnd=100,
        window_title="Settings",
        uia_texts=("Dark Mode",),
        control_states={"dark_mode_toggle": "off"},
    )
    immediate = ObservationSnapshot(
        observation_id="obs_imm",
        hwnd=100,
        window_title="Settings",
        uia_texts=("Dark Mode",),
        control_states={"dark_mode_toggle": "off"},
    )
    delayed = ObservationSnapshot(
        observation_id="obs_delayed",
        hwnd=100,
        window_title="Settings",
        uia_texts=("Dark Mode",),
        control_states={"dark_mode_toggle": "on"},
    )
    exp = ActionExpectation(
        action_id="act_toggle_1",
        observation_id="obs_before",
        expected_control_states={"dark_mode_toggle": "on"},
    )

    pending = settler.settle(before, immediate, None, exp)
    assert pending.stage == ExecutionStage.EXECUTED
    assert pending.verdict == OutcomeVerdict.NO_EFFECT

    settled = settler.settle(before, immediate, delayed, exp)
    assert settled.stage == ExecutionStage.VERIFIED
    assert settled.verdict == OutcomeVerdict.SUCCESS
    assert settled.settled_after_recheck is True


def test_nested_task_stack_enforces_reobserve_and_rejects_raw_coords() -> None:
    stack = NestedTaskStack()
    with pytest.raises(ValueError, match="raw screen coordinates"):
        stack.push_task(
            task_id="bad",
            goal="click",
            semantic_anchor="raw_xy:500,300",
            context_version=1,
            revision=1,
        )

    parent = stack.push_task(
        task_id="t_parent",
        goal="整理表格",
        semantic_anchor="uia:Excel.Sheet1.ColB",
        context_version=10,
        revision=1,
    )
    assert parent.state == "active"

    sub = stack.push_task(
        task_id="t_sub",
        goal="查一下汇率",
        semantic_anchor="uia:Browser.SearchBox",
        context_version=11,
        revision=2,
    )
    assert sub.state == "active"
    assert parent.state == "paused"
    assert stack.depth == 2

    done, resumed_parent = stack.complete_top_subtask()
    assert done is not None and done.state == "completed"
    assert resumed_parent is not None and resumed_parent.state == "reobserve_required"
    assert stack.can_resume_top() is False

    with pytest.raises(ValueError, match="newer context_version"):
        stack.confirm_parent_reobserved(10)

    stack.confirm_parent_reobserved(12)
    assert stack.can_resume_top() is True
    assert stack.current() is not None and stack.current().context_version == 12

    dropped = stack.cancel_all()
    assert len(dropped) == 1
    assert stack.depth == 0


def test_local_cli_discovery_and_live_context_async_delegator() -> None:
    fake_bins = {"claude": "C:/bin/claude.exe", "gemini": "C:/bin/gemini.exe"}
    providers = discover_local_cli_providers(which_fn=lambda name: fake_bins.get(name))
    avail = {p.name: p for p in providers if p.available}
    assert set(avail.keys()) == {"claude", "gemini"}
    assert all(p.authority_eligible is False for p in providers)

    snap = LiveContextSnapshot(
        context_version=5,
        foreground_hwnd=42,
        app_id="code.exe",
        display_id="DISPLAY1",
        dpi_scale=1.5,
        frame_id="fr_005",
        created_at_ms=10_000.0,
        ttl_ms=3_000.0,
    )
    assert snap.is_valid_for(now_ms=11_000.0, current_hwnd=42, current_display_id="DISPLAY1", current_dpi_scale=1.5)[0]
    assert not snap.is_valid_for(now_ms=14_000.0, current_hwnd=42, current_display_id="DISPLAY1", current_dpi_scale=1.5)[0]
    assert not snap.is_valid_for(now_ms=11_000.0, current_hwnd=99, current_display_id="DISPLAY1", current_dpi_scale=1.5)[0]
    assert not snap.is_valid_for(now_ms=11_000.0, current_hwnd=42, current_display_id="DISPLAY2", current_dpi_scale=1.5)[0]
    assert not snap.is_valid_for(now_ms=11_000.0, current_hwnd=42, current_display_id="DISPLAY1", current_dpi_scale=2.0)[0]

    orch = TaskOrchestrator(session_id="sess_live")
    delegator = AsyncLiveContextDelegator(orch)
    brief = delegator.compress_and_delegate(
        brief_id="bg_01",
        goal="修复单元测试并跑回归",
        snapshot=snap,
        spoken_clauses=["刚才那个报错", "修完跑一下测试"],
    )
    assert brief.requires_desktop_focus is False
    assert brief.context_version == 5
    assert len(delegator.pending_briefs()) == 1


def test_experience_store_scopes_ranks_decays_and_forbids_raw_coords() -> None:
    store = ExperienceStore(decay_half_life_ms=10_000.0)
    with pytest.raises(ValueError, match="raw screen coordinates"):
        store.record_outcome(
            entry_id="bad_xy",
            app_id="calc.exe",
            app_version="1.0",
            goal_class="compute",
            semantic_selector="raw_xy:120,240",
            precondition_sig="ready",
            postcondition_sig="result=7",
            outcome="success",
            now_ms=1000.0,
        )

    e_good = store.record_outcome(
        entry_id="e1",
        app_id="calc.exe",
        app_version="1.0",
        goal_class="compute",
        semantic_selector="uia:Button.Equals",
        precondition_sig="expr_entered",
        postcondition_sig="display_updated",
        outcome="success",
        now_ms=20_000.0,
    )
    assert e_good.authority_eligible is False

    store.record_outcome(
        entry_id="e2",
        app_id="calc.exe",
        app_version="1.0",
        goal_class="compute",
        semantic_selector="uia:Button.OldEquals",
        precondition_sig="expr_entered",
        postcondition_sig="display_updated",
        outcome="success",
        now_ms=1_000.0,
    )
    store.record_outcome(
        entry_id="e_unexp",
        app_id="calc.exe",
        app_version="1.0",
        goal_class="compute",
        semantic_selector="uia:Button.Close",
        precondition_sig="expr_entered",
        postcondition_sig="display_updated",
        outcome="unexpected",
        now_ms=20_000.0,
    )

    ranked = store.rank_candidates(app_id="calc.exe", goal_class="compute", now_ms=20_000.0)
    ids = [e.entry_id for e in ranked]
    assert ids == ["e1", "e2"]  # e1 fresher than e2; e_unexp paused and excluded
    assert store.rank_candidates(app_id="notepad.exe", goal_class="compute", now_ms=20_000.0) == []
    assert store.delete_entry("e2") is True
