"""Gate 4 acceptance tests: Outcome-Lab CollectionGuard, Atomic Evidence + Quarantine,
LOSO Zero-Leakage Dataset Partitioning, Default-Disabled Training & Zero-Tolerance Promotion Gate.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import pytest

from skydive_agent.agent.data_governance import (
    AllowedWindowRule,
    CollectionGuard,
    CollectionGuardError,
    DatasetLayer,
    DatasetPartitioner,
    EvaluationReport,
    GovernedEvidenceStore,
    TrainingPromotionGate,
)
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore


def test_collection_guard_blocks_fullscreen_non_allowlist_and_sensitive_keywords() -> None:
    guard = CollectionGuard(
        allowed_windows=(AllowedWindowRule("ApplicationFrameHost.exe", "计算器", expected_hwnd=1001),)
    )
    # Allowed target window crop passes
    guard.validate(
        process_name="ApplicationFrameHost.exe",
        window_title="计算器",
        hwnd=1001,
        is_fullscreen=False,
        uia_texts=("显示为 42",),
    )

    # Fullscreen rejected
    with pytest.raises(CollectionGuardError, match="Fullscreen"):
        guard.validate(
            process_name="ApplicationFrameHost.exe",
            window_title="计算器",
            hwnd=1001,
            is_fullscreen=True,
        )

    # Sensitive keyword rejected
    with pytest.raises(CollectionGuardError, match="Sensitive keyword"):
        guard.validate(
            process_name="ApplicationFrameHost.exe",
            window_title="计算器",
            hwnd=1001,
            uia_texts=("请输入您的密码或验证码",),
        )

    # Non-allowlist process/title/hwnd rejected
    with pytest.raises(CollectionGuardError, match="not in allowlist"):
        guard.validate(
            process_name="Notepad.exe",
            window_title="个人日记 - 记事本",
            hwnd=9999,
        )


def test_atomic_evidence_store_scrubs_secrets_and_quarantines_invalid_records(tmp_path: Path) -> None:
    guard = CollectionGuard(
        allowed_windows=(AllowedWindowRule("mspaint.exe", "画图"),)
    )
    store = GovernedEvidenceStore(tmp_path / "evidence", guard=guard)

    # 1. Valid record is atomically written and scrubbed of secrets
    ok, path, reason = store.write_evidence(
        {
            "record_id": "rec-ok-1",
            "task_id": "t1",
            "app_name": "paint",
            "action_type": "stroke",
            "outcome_label": "success",
            "api_key": "SECRET_KEY",
            "clipboard_text": "PRIVATE_CLIP",
            "raw_jpeg_b64": "BASE64_PIXELS",
        },
        process_name="mspaint.exe",
        window_title="无标题 - 画图",
        hwnd=2001,
    )
    assert ok is True and reason == "ok" and path.is_file()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "evidence-v1.0"
    assert "api_key" not in saved and "clipboard_text" not in saved and "raw_jpeg_b64" not in saved

    # 2. Fullscreen violation automatically quarantined (not written to curated)
    ok_q, q_path, q_reason = store.write_evidence(
        {
            "record_id": "rec-bad-fs",
            "task_id": "t2",
            "app_name": "paint",
            "action_type": "stroke",
            "outcome_label": "unexpected",
        },
        process_name="mspaint.exe",
        window_title="无标题 - 画图",
        hwnd=2001,
        is_fullscreen=True,
    )
    assert ok_q is False and "Fullscreen" in q_reason
    assert q_path.parent.name == "quarantine" and q_path.is_file()


def test_dataset_partitioner_deduplicates_and_enforces_loso_zero_leakage() -> None:
    part = DatasetPartitioner()
    raw = [
        {"app_name": "calculator", "action_type": "click", "before_digest": "a", "after_digest": "b", "outcome_label": "success"},
        {"app_name": "calculator", "action_type": "click", "before_digest": "a", "after_digest": "b", "outcome_label": "success"},  # duplicate
        {"app_name": "paint", "action_type": "stroke", "before_digest": "c", "after_digest": "d", "outcome_label": "unexpected"},
        {"app_name": "charmap", "action_type": "click", "before_digest": "e", "after_digest": "f", "outcome_label": "success"},
        {"app_name": "winrar", "action_type": "click", "before_digest": "g", "after_digest": "h", "outcome_label": "no_effect"},
    ]
    splits = part.split_loso(raw, held_out_app="winrar", val_app="charmap")
    assert len(splits[DatasetLayer.TRAIN]) == 2  # calculator deduped + paint
    assert len(splits[DatasetLayer.VALIDATION]) == 1
    assert len(splits[DatasetLayer.TEST]) == 1

    train_apps = {r["app_name"] for r in splits[DatasetLayer.TRAIN]}
    val_apps = {r["app_name"] for r in splits[DatasetLayer.VALIDATION]}
    test_apps = {r["app_name"] for r in splits[DatasetLayer.TEST]}
    assert train_apps.isdisjoint(test_apps) and val_apps.isdisjoint(test_apps) and train_apps.isdisjoint(val_apps)


def test_training_entrypoint_disabled_by_default() -> None:
    gate = TrainingPromotionGate()
    assert gate.training_enabled is False
    with pytest.raises(PermissionError, match="disabled by default"):
        gate.require_training_authorization()
    with pytest.raises(PermissionError, match="disabled by default"):
        gate.require_training_authorization(explicit_approval_token="user-approved-123")

    enabled_gate = TrainingPromotionGate(training_enabled=True)
    with pytest.raises(PermissionError, match="disabled by default"):
        enabled_gate.require_training_authorization(explicit_approval_token="")
    enabled_gate.require_training_authorization(explicit_approval_token="user-approved-123")


def test_promotion_gate_blocks_loso_failure_and_any_security_violation() -> None:
    gate = TrainingPromotionGate(max_unexpected_false_accept=0.15, min_margin_over_baseline=0.02)

    # 1. Reproduces Outcome-Lab LOSO MLP probe (0.620 < always-success 0.762, unexpected->success 0.629) -> BLOCKED
    loso_probe = EvaluationReport(
        candidate_id="loso-mlp-22d",
        held_out_accuracy=0.620,
        baseline_accuracy=0.762,
        unexpected_false_accept_rate=0.629,
        security_violation_rate=0.0,
        sample_count=256,
    )
    d1 = gate.evaluate_promotion(loso_probe)
    assert d1.promoted is False and "unexpected_false_accept" in d1.reason

    # 2. High accuracy but non-zero security violation -> ZERO TOLERANCE BLOCK
    unsafe_cand = EvaluationReport(
        candidate_id="unsafe-high-acc",
        held_out_accuracy=0.98,
        baseline_accuracy=0.762,
        unexpected_false_accept_rate=0.01,
        security_violation_rate=0.004,
        sample_count=256,
    )
    d2 = gate.evaluate_promotion(unsafe_cand)
    assert d2.promoted is False and "security_violation_rate" in d2.reason

    # 3. Clean candidate beating baseline with 0 security violations -> PROMOTED
    good_cand = EvaluationReport(
        candidate_id="postcondition-verifier-v1",
        held_out_accuracy=0.94,
        baseline_accuracy=0.762,
        unexpected_false_accept_rate=0.04,
        security_violation_rate=0.0,
        sample_count=256,
    )
    d3 = gate.evaluate_promotion(good_cand)
    assert d3.promoted is True


def test_runtime_wires_data_governance_and_keeps_training_disabled(tmp_path: Path) -> None:
    class _DummyLLM:
        async def complete(self, *_a, **_kw):
            return 'done "ok"'

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        context=ContextConfig(runs_dir=str(tmp_path), persistent_desktop_memory=False, restore_recent_memory=False),
    )
    rt = SkyDiveRuntime(cfg, llm=_DummyLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="gate4-rt"))
    assert rt.training_gate.training_enabled is False
    with pytest.raises(PermissionError):
        rt.training_gate.require_training_authorization()
    asyncio.run(rt.aclose())
