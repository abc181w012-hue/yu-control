"""Five-stage agent execution pipeline: Perception -> Plan -> Ground -> Execute -> Verify."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Any, Callable

from ..actions.executor import ActionExecutor
from ..types import ActionCommand, ActionResult, ScreenFrame
from .frame_ops import annotate_pointer_marker, crop_pointer_roi, visual_diff_ratio
from .reflector import PostActionReflector, ProactiveStateCleanup, ReflectionReport


@dataclass
class StepTelemetry:
    step: int
    perception_ms: float = 0.0
    plan_ms: float = 0.0
    ground_ms: float = 0.0
    execute_ms: float = 0.0
    verify_ms: float = 0.0
    verify_skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "perception_ms": round(self.perception_ms, 1),
            "plan_ms": round(self.plan_ms, 1),
            "ground_ms": round(self.ground_ms, 1),
            "execute_ms": round(self.execute_ms, 1),
            "verify_ms": round(self.verify_ms, 1),
            "verify_skipped": self.verify_skipped,
        }


class PerceptionStage:
    """Builds screen + UIA/OCR context and measures visual change between frames."""

    def __init__(
        self,
        *,
        extra_context_provider: Callable[[ScreenFrame], str] | None = None,
        semantic_diff_fn: Callable[[bytes | None, bytes | None], float] | None = None,
    ) -> None:
        self.extra_context_provider = extra_context_provider
        self.semantic_diff_fn = semantic_diff_fn

    def compute_change_score(self, prev_jpg: bytes | None, curr_jpg: bytes | None) -> float:
        if self.semantic_diff_fn is not None:
            return float(self.semantic_diff_fn(prev_jpg, curr_jpg))
        if prev_jpg is None or curr_jpg is None:
            return 1.0
        return visual_diff_ratio(prev_jpg, curr_jpg)

    def build_frame_context(
        self,
        frame: ScreenFrame | None,
        *,
        coord_space: str,
        target: str,
        uia_first: bool,
        uia_max_elements: int = 24,
        uia_max_depth: int = 10,
        uia_timeout_ms: int = 150,
    ) -> str:
        if frame is None:
            return ""
        if coord_space == "pixel":
            note = (
                f"Screenshot resolution: {frame.width}x{frame.height} pixels "
                f"(X in 0..{frame.width}, Y in 0..{frame.height}).\n"
            )
        else:
            note = "Coordinates: normalized 0..1000.\n"

        if uia_first and target == "windows":
            try:
                from ..actions.windows_uia import uia_context_text

                hint = uia_context_text(
                    frame.width,
                    frame.height,
                    bounds=frame.bounds,
                    max_elements=int(uia_max_elements),
                    max_depth=int(uia_max_depth),
                    timeout_ms=int(uia_timeout_ms),
                )
            except Exception:
                hint = ""
            if hint:
                note += (
                    "Windows UI Automation elements (centers mapped to this screenshot; "
                    "prefer `click_element N` or `set_text N \"text\"` for exact native control execution, "
                    "or click the listed @(X,Y) center):\n"
                    + hint
                    + "\n"
                )

        if self.extra_context_provider is not None:
            try:
                extra = (self.extra_context_provider(frame) or "").strip()
            except Exception:
                extra = ""
            if extra:
                note += extra + "\n"
        return note


class PlannerStage:
    """Detects oscillating action cycles and manages step-level planning checks."""

    def detect_cycle(self, signatures: list[str]) -> int:
        for k in (1, 2, 3):
            if len(signatures) >= 2 * k and signatures[-k:] == signatures[-2 * k : -k]:
                return k
        return 0


class GroundingStage:
    """Prepares visual grounding aids such as pointer markers and local ROI crops."""

    def annotate_pointer(
        self,
        frame: ScreenFrame,
        x: float,
        y: float,
        *,
        coord_space: str,
        label: str = "",
        extra_points: list[tuple[float, float]] | None = None,
    ) -> ScreenFrame:
        return annotate_pointer_marker(
            frame,
            x,
            y,
            coord_space=coord_space,
            label=label,
            extra_points=extra_points,
        )

    def crop_roi(
        self,
        frame: ScreenFrame,
        x: float,
        y: float,
        *,
        coord_space: str,
        roi_size: int = 320,
        out_size: int = 448,
    ) -> ScreenFrame | None:
        return crop_pointer_roi(
            frame,
            x,
            y,
            coord_space=coord_space,
            roi_size=roi_size,
            out_size=out_size,
        )


class ExecutionStage:
    """Dispatches individual action commands with partial-speech safety gating."""

    async def execute_command(
        self,
        executor: ActionExecutor,
        cmd: ActionCommand,
        frame: ScreenFrame | None,
        *,
        early_partial: bool = False,
        safe_partial_verbs: set[str] | frozenset[str] = frozenset(),
    ) -> ActionResult:
        if early_partial and cmd.verb.lower() not in safe_partial_verbs:
            return ActionResult(
                command=cmd,
                ok=True,
                error="deferred_until_final_speech",
                elapsed_ms=0.0,
                simulated=True,
            )
        t0 = time.perf_counter()
        res = await executor.execute(cmd, frame)
        if res.elapsed_ms <= 0.0:
            res = replace(res, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        return res


class VerificationStage:
    """Wraps post-action reflection and exposes a pluggable latent-space gate for Phase 2."""

    def __init__(
        self,
        reflector: PostActionReflector,
        *,
        latent_gate_fn: Callable[[ScreenFrame | None, ScreenFrame | None, list[ActionResult]], bool] | None = None,
    ) -> None:
        self.reflector = reflector
        self.latent_gate_fn = latent_gate_fn

    def should_invoke_reflector(
        self,
        pre_frame: ScreenFrame | None,
        post_frame: ScreenFrame | None,
        action_results: list[ActionResult],
        *,
        loop_note: str = "",
        stale_note: str = "",
    ) -> bool:
        if loop_note or stale_note:
            return True
        if any(not r.ok for r in action_results):
            return True
        if self.latent_gate_fn is not None:
            return bool(self.latent_gate_fn(pre_frame, post_frame, action_results))
        return True

    async def evaluate(self, **kwargs: Any) -> ReflectionReport:
        return await self.reflector.evaluate(**kwargs)

    async def evaluate_with_recall(self, **kwargs: Any) -> ReflectionReport:
        return await self.reflector.evaluate_with_recall(**kwargs)

    async def evaluate_with_bash(self, **kwargs: Any) -> ReflectionReport:
        return await self.reflector.evaluate_with_bash(**kwargs)

    async def cleanup_proactive_state(self, **kwargs: Any) -> ProactiveStateCleanup:
        return await self.reflector.cleanup_proactive_state(**kwargs)


class AgentPipeline:
    """Container wiring the five stages so Phase 2/3 modules can be swapped cleanly."""

    def __init__(self, reflector: PostActionReflector) -> None:
        self.perception = PerceptionStage()
        self.planner = PlannerStage()
        self.grounding = GroundingStage()
        self.execution = ExecutionStage()
        self.verification = VerificationStage(reflector)
