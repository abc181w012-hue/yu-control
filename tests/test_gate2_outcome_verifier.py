"""Gate 2 acceptance tests: Observation freshness, Action-conditioned OutcomeVerifier,
non-idempotent retry guard, runtime Trace wiring, and Outcome-Lab 3-class evaluation.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from skydive_agent.agent.outcome_verifier import (
    ActionExpectation,
    ObservationSnapshot,
    OutcomeVerdict,
    OutcomeVerifier,
    RetryPolicy,
)
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore


def test_observation_freshness_rejects_expired_ttl_window_switch_and_dpi_change() -> None:
    v = OutcomeVerifier()
    before = ObservationSnapshot(
        observation_id="obs-1",
        captured_monotonic_ms=10_000.0,
        ttl_ms=2_000.0,
        hwnd=1001,
        process_name="CalculatorApp.exe",
        window_title="计算器",
        dpi_scale=1.25,
        screen_topology_hash="topo-a",
    )
    exp = ActionExpectation(
        action_id="act-1",
        observation_id="obs-1",
        target_hwnd=1001,
        target_process="CalculatorApp.exe",
    )

    # Fresh & identical target -> valid
    assert v.validate_observation_freshness(before, before, exp, now_monotonic_ms=11_000.0).valid is True

    # Expired TTL -> invalid
    chk_ttl = v.validate_observation_freshness(before, before, exp, now_monotonic_ms=12_500.0)
    assert chk_ttl.valid is False and "observation_expired" in chk_ttl.reason

    # Window switched -> invalid
    switched = ObservationSnapshot(
        observation_id="obs-2",
        captured_monotonic_ms=10_500.0,
        hwnd=2002,
        process_name="Weixin.exe",
        window_title="微信",
        dpi_scale=1.25,
        screen_topology_hash="topo-a",
    )
    chk_hwnd = v.validate_observation_freshness(before, switched, exp, now_monotonic_ms=10_600.0)
    assert chk_hwnd.valid is False and "target_hwnd_changed" in chk_hwnd.reason

    # DPI scale changed -> invalid
    dpi_changed = ObservationSnapshot(
        observation_id="obs-3",
        captured_monotonic_ms=10_500.0,
        hwnd=1001,
        process_name="CalculatorApp.exe",
        window_title="计算器",
        dpi_scale=1.50,
        screen_topology_hash="topo-a",
    )
    chk_dpi = v.validate_observation_freshness(before, dpi_changed, exp, now_monotonic_ms=10_600.0)
    assert chk_dpi.valid is False and "dpi_scale_changed" in chk_dpi.reason


def test_conditioned_verifier_distinguishes_success_no_effect_and_unexpected() -> None:
    v = OutcomeVerifier()

    # 1. Calculator success (display becomes 42)
    b_calc = ObservationSnapshot(
        observation_id="obs-c1",
        hwnd=101,
        process_name="CalculatorApp.exe",
        window_title="计算器",
        uia_signature_hash="sig-0",
        uia_texts=("显示为 0",),
    )
    a_calc_ok = ObservationSnapshot(
        observation_id="obs-c2",
        hwnd=101,
        process_name="CalculatorApp.exe",
        window_title="计算器",
        uia_signature_hash="sig-42",
        uia_texts=("显示为 42",),
    )
    exp_calc = ActionExpectation(
        action_id="a1",
        observation_id="obs-c1",
        expected_uia_contains=("显示为 42",),
    )
    r_ok = v.verify_action_outcome(b_calc, a_calc_ok, exp_calc, pixel_mean_abs=1.2, pixel_frac_gt10=0.02)
    assert r_ok.verdict == OutcomeVerdict.SUCCESS
    assert r_ok.can_auto_retry is False

    # 2. Calculator unexpected (divide by zero error — pixel & UIA BOTH changed, must NOT be classified as success!)
    a_calc_err = ObservationSnapshot(
        observation_id="obs-c3",
        hwnd=101,
        process_name="CalculatorApp.exe",
        window_title="计算器",
        uia_signature_hash="sig-err",
        uia_texts=("除数不能为零",),
    )
    r_err = v.verify_action_outcome(b_calc, a_calc_err, exp_calc, pixel_mean_abs=6.5, pixel_frac_gt10=0.22)
    assert r_err.verdict == OutcomeVerdict.UNEXPECTED
    assert r_err.can_auto_retry is False

    # 3. WinRAR wrong selection (selected 2 files instead of 1 — changed, postcondition unmet -> UNEXPECTED)
    b_rar = ObservationSnapshot(
        observation_id="obs-r1",
        hwnd=202,
        process_name="WinRAR.exe",
        window_title="winrar-sandbox",
        uia_signature_hash="rar-0",
        uia_texts=("已经选择 0 字节(0 个文件)",),
    )
    a_rar_wrong = ObservationSnapshot(
        observation_id="obs-r2",
        hwnd=202,
        process_name="WinRAR.exe",
        window_title="winrar-sandbox",
        uia_signature_hash="rar-2",
        uia_texts=("已经选择 30 字节(2 个文件)",),
    )
    exp_rar = ActionExpectation(
        action_id="a2",
        observation_id="obs-r1",
        expected_uia_contains=("已经选择 10 字节(1 个文件)",),
    )
    r_wrong = v.verify_action_outcome(b_rar, a_rar_wrong, exp_rar, pixel_mean_abs=1.48, pixel_frac_gt10=0.0105)
    assert r_wrong.verdict == OutcomeVerdict.UNEXPECTED
    assert r_wrong.can_auto_retry is False

    # 4. No effect (no UIA change and no significant pixel change)
    r_noop = v.verify_action_outcome(b_rar, b_rar, exp_rar, pixel_mean_abs=0.05, pixel_frac_gt10=0.0)
    assert r_noop.verdict == OutcomeVerdict.NO_EFFECT


def test_non_idempotent_action_never_allows_blind_retry() -> None:
    v = OutcomeVerifier()
    snap = ObservationSnapshot(observation_id="obs-n1", hwnd=303, window_title="支付确认", uia_texts=("待提交",))

    exp_non_idem = ActionExpectation(
        action_id="pay-1",
        observation_id="obs-n1",
        expected_uia_contains=("已完成",),
        retry_policy=RetryPolicy.NON_IDEMPOTENT_NO_BLIND_RETRY,
    )
    res_non_idem = v.verify_action_outcome(snap, snap, exp_non_idem)
    assert res_non_idem.verdict == OutcomeVerdict.NO_EFFECT
    assert res_non_idem.can_auto_retry is False

    exp_idem = ActionExpectation(
        action_id="focus-1",
        observation_id="obs-n1",
        expected_uia_contains=("已展开",),
        retry_policy=RetryPolicy.IDEMPOTENT_SAFE,
    )
    res_idem = v.verify_action_outcome(snap, snap, exp_idem)
    assert res_idem.verdict == OutcomeVerdict.NO_EFFECT
    assert res_idem.can_auto_retry is True


def test_unexpected_modal_focus_steal_classified_as_unexpected() -> None:
    v = OutcomeVerifier()
    b = ObservationSnapshot(observation_id="obs-m1", hwnd=401, window_title="画图")
    a = ObservationSnapshot(observation_id="obs-m2", hwnd=999, window_title="未知弹窗")
    exp = ActionExpectation(action_id="draw-1", observation_id="obs-m1", allow_window_switch=False)
    res = v.verify_action_outcome(b, a, exp)
    assert res.verdict == OutcomeVerdict.UNEXPECTED
    assert "unexpected_window_change" in res.reason


def test_outcome_lab_batch_evaluator_metrics_and_zero_unexpected_false_accept() -> None:
    v = OutcomeVerifier()
    b = ObservationSnapshot(observation_id="o0", hwnd=10, uia_signature_hash="s0", uia_texts=("0",))
    a_ok = ObservationSnapshot(observation_id="o1", hwnd=10, uia_signature_hash="s1", uia_texts=("7",))
    a_wrong = ObservationSnapshot(observation_id="o2", hwnd=10, uia_signature_hash="s2", uia_texts=("8",))
    exp = ActionExpectation(action_id="k1", observation_id="o0", expected_uia_contains=("7",))

    report = v.evaluate_labeled_samples([
        (b, a_ok, exp, "success", 1.1, 0.01),
        (b, b, exp, "no_effect", 0.0, 0.0),
        (b, a_wrong, exp, "unexpected", 1.2, 0.01),
    ])
    assert report["total"] == 3
    assert report["accuracy"] == 1.0
    assert report["unexpected_as_success"] == 0
    assert report["unexpected_false_accept_rate"] == 0.0


def test_runtime_verify_step_outcome_records_verifier_done_trace(tmp_path: Path) -> None:
    class _DummyLLM:
        async def complete(self, *_a, **_kw):
            return 'done "ok"'

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        context=ContextConfig(runs_dir=str(tmp_path), persistent_desktop_memory=False, restore_recent_memory=False),
    )
    rt = SkyDiveRuntime(cfg, llm=_DummyLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="gate2-rt"))
    b = ObservationSnapshot(observation_id="rt-o1", hwnd=501, window_title="记事本", uia_signature_hash="u1", uia_texts=("旧",))
    a = ObservationSnapshot(observation_id="rt-o2", hwnd=501, window_title="记事本", uia_signature_hash="u2", uia_texts=("新",))
    exp = ActionExpectation(action_id="rt-a1", observation_id="rt-o1", expected_uia_contains=("新",))

    res = rt.verify_step_outcome(b, a, exp, task_id="task-g2", trace_id="trace-g2")
    assert res.verdict == OutcomeVerdict.SUCCESS

    spans = rt.scheduler.trace.recent_spans(task_id="task-g2")
    assert len(spans) == 1
    assert spans[0]["stage"] == "verifier_done"
    assert spans[0]["verification_status"] == "success"
    assert spans[0]["action_id"] == "rt-a1"
    asyncio.run(rt.aclose())
