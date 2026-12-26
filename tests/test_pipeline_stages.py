from __future__ import annotations

import asyncio

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.pipeline import (
    ExecutionStage,
    PerceptionStage,
    PlannerStage,
    StepTelemetry,
    VerificationStage,
)
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


class _DummyReflector:
    pass


def test_planner_detects_cycles() -> None:
    planner = PlannerStage()
    assert planner.detect_cycle(["a", "b", "c"]) == 0
    assert planner.detect_cycle(["a", "a"]) == 1
    assert planner.detect_cycle(["a", "b", "a", "b"]) == 2
    assert planner.detect_cycle(["a", "b", "c", "a", "b", "c"]) == 3


def test_perception_extra_context_and_semantic_diff() -> None:
    frame = ScreenFrame(jpeg_bytes=b"fake", width=1920, height=1080, ts=0.0, seq=1)
    stage = PerceptionStage(
        extra_context_provider=lambda fr: f"WinRT OCR markers for {fr.width}x{fr.height}",
        semantic_diff_fn=lambda a, b: 0.42,
    )
    note = stage.build_frame_context(frame, coord_space="pixel", target="linux", uia_first=False)
    assert "1920x1080" in note
    assert "WinRT OCR markers" in note
    assert stage.compute_change_score(b"1", b"2") == 0.42


def test_execution_stage_partial_speech_gate_and_verification_gate() -> None:
    exec_stage = ExecutionStage()
    executor = DryRunExecutor()
    cmd_unsafe = ActionCommand(verb="type", args={"text": "hello"}, raw='type "hello"')
    res_deferred = asyncio.run(
        exec_stage.execute_command(
            executor,
            cmd_unsafe,
            None,
            early_partial=True,
            safe_partial_verbs=frozenset({"say", "scroll"}),
        )
    )
    assert res_deferred.simulated is True
    assert res_deferred.error == "deferred_until_final_speech"

    ver = VerificationStage(_DummyReflector(), latent_gate_fn=lambda pre, post, res: False)  # type: ignore[arg-type]
    ok_res = [ActionResult(command=cmd_unsafe, ok=True, elapsed_ms=1.0)]
    assert ver.should_invoke_reflector(None, None, ok_res) is False
    assert ver.should_invoke_reflector(None, None, ok_res, loop_note="loop") is True

    tel = StepTelemetry(step=1, perception_ms=5.12, execute_ms=12.34)
    assert tel.to_dict()["perception_ms"] == 5.1
