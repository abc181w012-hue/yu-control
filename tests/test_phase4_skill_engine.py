"""Unit tests for LL-0.9 Phase 4 P1: Skill Engine preconditions, anti-blind-coordinate guard,
postconditions, failure recovery, and skill lifecycle controls.
"""
from __future__ import annotations

from pathlib import Path

from skydive_agent.context.macro_store import SkillEngine, contains_raw_coordinate_actions
from skydive_agent.types import ActionCommand, ActionResult


def _ok_res(verb: str, raw: str, elapsed_ms: float = 12.0) -> ActionResult:
    return ActionResult(
        command=ActionCommand(verb=verb, args={}, raw=raw),
        ok=True,
        elapsed_ms=elapsed_ms,
    )


def test_skill_only_compiles_from_verified_executions(tmp_path: Path) -> None:
    eng = SkillEngine(tmp_path / "skills.json", min_success_count=1)
    assert eng.record_success("打开记事本", [_ok_res("open_app", 'open_app "Notepad"')], verified=False) is None
    assert eng.list_skills() == []

    entry = eng.record_success(
        "打开记事本",
        [_ok_res("open_app", 'open_app "Notepad"')],
        verified=True,
        app_identity="Desktop",
        source="verified_execution",
    )
    assert entry is not None
    assert entry.postconditions.get("expected_app") == "Notepad"
    assert entry.source == "verified_execution"
    assert entry.skill_version == 1


def test_skill_preconditions_block_blind_coordinate_replay_on_app_or_layout_change(tmp_path: Path) -> None:
    eng = SkillEngine(tmp_path / "skills.json", min_success_count=1)
    raw_actions = [_ok_res("click", "click 520 310")]
    assert contains_raw_coordinate_actions(["click 520 310"])

    entry = eng.record_success(
        "点发送按钮",
        raw_actions,
        verified=True,
        app_identity="WeChat",
        frame_size=(1280, 720),
    )
    assert entry is not None

    # Exact matching app + frame layout -> allowed
    ok, reason = eng.check_preconditions(entry, foreground_title="WeChat", frame_size=(1280, 720))
    assert ok and reason == "ok"

    # Foreground window switched -> MUST reject blind coordinate replay
    ok_app, reason_app = eng.check_preconditions(entry, foreground_title="Chrome", frame_size=(1280, 720))
    assert not ok_app and "app_mismatch" in reason_app
    assert eng.match("点发送按钮", foreground_title="Chrome", frame_size=(1280, 720)) is None

    # Resolution/layout changed -> MUST reject blind coordinate replay
    ok_lay, reason_lay = eng.check_preconditions(entry, foreground_title="WeChat", frame_size=(1920, 1080))
    assert not ok_lay and "layout_mismatch" in reason_lay


def test_skill_lifecycle_disable_enable_delete_and_failure_demotion(tmp_path: Path) -> None:
    store_path = tmp_path / "skills.json"
    eng = SkillEngine(store_path, min_success_count=1)
    eng.record_success("刷新页面", [_ok_res("press", "press f5")], verified=True)
    assert eng.match("刷新页面") is not None

    # Disable -> match returns None
    assert eng.disable_skill("刷新页面") is True
    assert eng.match("刷新页面") is None

    # Re-enable -> match works again
    assert eng.enable_skill("刷新页面") is True
    assert eng.match("刷新页面") is not None

    # Repeated failures exceeding success_count auto-disable the skill
    eng.record_failure("刷新页面", reason="postcondition_failed")
    eng.record_failure("刷新页面", reason="postcondition_failed")
    assert eng.match("刷新页面") is None

    # Persistence across reload & deletion
    reloaded = SkillEngine(store_path, min_success_count=1)
    listed = reloaded.list_skills()
    assert len(listed) == 1 and listed[0]["enabled"] is False
    assert listed[0]["last_error"] == "postcondition_failed"
    assert reloaded.delete_skill("刷新页面") is True
    assert reloaded.list_skills() == []
