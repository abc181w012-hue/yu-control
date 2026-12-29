"""Unit tests for LL-0.9 Phase 1 P0: local window switching, Recent Project Registry,
post-action verification (`Verified / SentNotVerified / Failed`), and 0-LLM routing.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from skydive_agent.actions.local_fast_ops import (
    RecentProjectRegistry,
    WindowEntry,
    open_recent_project,
    select_target_window,
    switch_to_window,
    verify_app_opened,
)
from skydive_agent.actions.parser import match_local_fast_lane


def test_fast_lane_routes_window_switch_and_recent_project_without_llm() -> None:
    sw_prev = match_local_fast_lane("切到刚才那个窗口", target="windows")
    assert sw_prev is not None and len(sw_prev) == 1
    assert sw_prev[0].verb == "switch_window"
    assert sw_prev[0].args["target"] == "__prev__"

    sw_chrome = match_local_fast_lane("切换到浏览器", target="windows")
    assert sw_chrome is not None and sw_chrome[0].verb == "switch_window"
    assert sw_chrome[0].args["target"] == "浏览器"

    recent = match_local_fast_lane("打开我刚才做的那个项目", target="windows")
    assert recent is not None and len(recent) == 1
    assert recent[0].verb == "open_recent_project"
    assert recent[0].args["query"] == "__latest__"


def test_select_target_window_mru_skips_self_and_foreground() -> None:
    wins = [
        WindowEntry(hwnd=10, title="鱼control", process_name="yu-island.exe"),
        WindowEntry(hwnd=20, title="Current Chrome", process_name="chrome.exe"),
        WindowEntry(hwnd=30, title="report.docx - WPS Office", process_name="wps.exe"),
        WindowEntry(hwnd=40, title="Untitled - Notepad", process_name="notepad.exe"),
    ]
    prev = select_target_window("__prev__", wins, foreground_hwnd=20)
    assert prev is not None and prev.hwnd == 30

    hit_wps = select_target_window("WPS", wins, foreground_hwnd=20)
    assert hit_wps is not None and hit_wps.hwnd == 30

    hit_np = select_target_window("记事本", wins, foreground_hwnd=20)
    assert hit_np is not None and hit_np.hwnd == 40

    target, ver = switch_to_window("记事本", dry_run=True, windows_override=wins)
    assert target is not None and target.hwnd == 40
    assert ver.status == "Verified"


def test_recent_project_registry_privacy_ranking_and_clarification(tmp_path: Path) -> None:
    p_old = tmp_path / "alpha-app"
    p_new = tmp_path / "beta-engine"
    p_secret = tmp_path / "my_passwords_vault"
    p_old.mkdir()
    p_new.mkdir()
    p_secret.mkdir()

    now = time.time()
    os.utime(p_old, (now - 7200, now - 7200))
    os.utime(p_new, (now - 10, now - 10))
    os.utime(p_secret, (now, now))

    reg = RecentProjectRegistry(extra_roots=[tmp_path])
    listed = reg.list_recent()
    names = [e.name for e in listed]
    # Privacy exclusion filters out password vault
    assert "my_passwords_vault" not in names
    assert names == ["beta-engine", "alpha-app"]

    # Clear recency lead (>1800s) -> high-confidence direct open
    res_clear = reg.resolve("__latest__")
    assert res_clear.action == "open"
    assert res_clear.chosen is not None and res_clear.chosen.name == "beta-engine"

    # Two close-in-time projects -> must clarify instead of guessing
    os.utime(p_old, (now - 120, now - 120))
    res_ambig = reg.resolve("__latest__")
    assert res_ambig.action == "clarify"
    assert "beta-engine" in res_ambig.message and "alpha-app" in res_ambig.message

    # Explicit open_recent_project in dry_run returns Verified
    os.utime(p_old, (now - 7200, now - 7200))
    open_res, ver = open_recent_project("__latest__", registry=reg, dry_run=True)
    assert open_res.action == "open"
    assert ver.status == "Verified"


def test_verify_app_opened_distinguishes_verified_and_sent_not_verified() -> None:
    wins = [WindowEntry(hwnd=101, title="无标题 - 记事本", process_name="notepad.exe")]
    ver_ok = verify_app_opened("Notepad", timeout_ms=150, dry_run=False, windows_provider=lambda: wins)
    assert ver_ok.status == "Verified"

    ver_miss = verify_app_opened("WPS Office", timeout_ms=120, dry_run=False, windows_provider=lambda: wins)
    assert ver_miss.status == "SentNotVerified"
