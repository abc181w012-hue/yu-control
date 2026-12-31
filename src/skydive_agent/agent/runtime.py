"""7x24 always-on streaming runtime with:
a) No-CoT fast streaming model -> actions execute IMMEDIATELY line-by-line while tokens are still streaming.
b) Post-action low-thinking model -> strict JSON deciding `task_completed`, `should_continue`, and `next_action_plan`.
c) Shared 32K KV-cache memory (immutable system prompt + append-only timestamped screenshots/actions)
   + persistent `history.txt` & `frames/` archive.
"""
from __future__ import annotations

import asyncio
from collections import deque
import math
import re
import inspect
import time
from typing import Any, Awaitable, Callable

from ..actions.bash_tool import parse_bash_directive, run_safe_bash
from ..actions.executor import (
    ActionExecutor,
    DryRunExecutor,
    MacOSExecutor,
    capture_macos_screen,
    capture_platform_screen,
    check_macos_permissions,
    check_platform_permissions,
    make_platform_executor,
    normalize_device_target,
)
from ..actions.parser import (
    LineActionParser,
    match_instant_clear,
    match_instant_partial_prep,
    match_local_fast_lane,
    parse_action_line,
)
from ..audio.asr import FastASR, make_asr
from ..audio.vad import StreamingVAD, make_vad
from ..config import AppConfig
from ..context.history_store import HistoryStore, parse_recall_directive
from ..context.macro_store import MacroStore
from ..context.memory import SharedKVCacheMemory32K
from ..context.trajectory_store import TrajectoryStore
from .scheduler import NestedTaskStack, PriorityClass, PriorityScheduler
from .outcome_verifier import (
    ActionExpectation,
    DelayedToggleSettlement,
    ObservationSnapshot,
    OutcomeResult,
    OutcomeVerifier,
    ScrollPanelVerifier,
)
from .orchestrator import (
    ApprovalCheck,
    AsyncLiveContextDelegator,
    ExecutionPlan,
    RouteDecision,
    TaskOrchestrator,
    discover_local_cli_providers,
)
from .data_governance import (
    GovernedEvidenceStore,
    TrainingPromotionGate,
)
from .mcp_hub import McpHub
from .skills_memory import ExperienceStore, LayeredMemoryStore, SkillRegistry
from ..llm.client import DualModeLLM, UnifiedDualModeLLM
from ..types import ActionCommand, ActionResult, EngineEvent, ReflectionDecision, ScreenFrame, format_ts
from .audio_pipeline import feed_vad_pcm, flush_vad_audio, run_partial_speech_step
from .frame_ops import (
    annotate_pointer_marker,
    crop_pointer_roi,
    crop_second_look_roi,
    downscale_frame,
    sample_motion_frames,
    visual_diff_ratio,
)
from .latent_predictor import ActionLatentPredictor
from .latent_verifier import LatentStateVerifier
from .pipeline import AgentPipeline, StepTelemetry
from .prompts import build_system_prompt
from .reflector import PostActionReflector

EventCallback = Callable[[EngineEvent], Awaitable[None] | None]
_OVERLAY_VERBS = frozenset({"pen", "marker", "label", "caption", "clear"})
_NON_GUI_TRAJECTORY_VERBS = _OVERLAY_VERBS | frozenset({
    "done", "noop", "say", "look", "wait", "escalate", "clear",
})
_PURE_STOP_COMMAND_RE = re.compile(
    r"^(?:(?:鱼鱼|小鱼|助手)[,，、\s]*)?(?:停|停一下|停下|停止|别动|别点了|别点|不要动|取消|算了|先别动|stop|cancel|abort)[\s。.!！~～]*$",
    re.IGNORECASE,
)
_PURE_CHAT_BLOCK_RE = re.compile(
    r"(?:打开|关闭|关掉|点|点击|双击|右键|拖动|拖拽|输入|打字|写入|写一|写个|帮我写|新建|创建|生成|画|圈出|标注|"
    r"截图|截屏|看下屏幕|看看屏幕|屏幕上|当前屏幕|这个页面|这个窗口|上面|下面|左边|右边|复制|粘贴|保存|删除|删掉|清空|"
    r"搜索|搜一下|查一下|最小化|最大化|切换|滚动|上滑|下滑|静音|音量|播放|暂停|ppt|cad|word|excel|wps|文件|文件夹|桌面|浏览器|微信|"
    r"open|click|type|write|draw|scroll|press|hotkey|close|delete|search|screen|window)",
    re.IGNORECASE,
)
_PURE_CHAT_HINT_RE = re.compile(
    r"(?:是什么|是谁|为什么|怎么理解|什么意思|讲个|讲一个|聊|解释|介绍|区别|对比|推荐|翻译|算一下|等于几|多少|吗[?？]?$|[?？]$)",
    re.IGNORECASE,
)


def _is_pure_chat_query(goal: str) -> bool:
    s = (goal or "").strip()
    if not s or len(s) > 120:
        return False
    if _PURE_CHAT_BLOCK_RE.search(s):
        return False
    return bool(_PURE_CHAT_HINT_RE.search(s))


_EARLY_PARTIAL_SAFE_VERBS = _OVERLAY_VERBS | frozenset({
    "say", "open_app", "open_url", "wait", "noop",
})
_FAST_OUTPUT = (
    "Emit exactly one GUI command, or stream the full sequence of screen overlay lines followed by done, "
    'or reply with `say "..."` + `done` (never output `noop` to a direct user request). No thinking or prose.'
)


class SkyDiveRuntime:
    def __init__(
        self,
        cfg: AppConfig | None = None,
        *,
        llm: DualModeLLM | None = None,
        asr: FastASR | None = None,
        executor: ActionExecutor | None = None,
        history: HistoryStore | None = None,
        frame_provider: Callable[[int], ScreenFrame] | None = None,
        fresh_frame_provider: Callable[[int], ScreenFrame | Awaitable[ScreenFrame] | None] | None = None,
    ):
        self.cfg = cfg or AppConfig()
        if history is not None:
            self.history: HistoryStore = history
        elif self.cfg.context.persistent_desktop_memory:
            self.history = HistoryStore(
                self.cfg.context.runs_dir,
                session_id=self.cfg.context.desktop_memory_id,
                include_legacy_sessions=True,
                frames_max_files=self.cfg.context.frames_max_files,
                frames_max_mb=self.cfg.context.frames_max_mb,
                frames_retention_days=self.cfg.context.frames_retention_days,
            )
        else:
            self.history = HistoryStore(
                self.cfg.context.runs_dir,
                frames_max_files=self.cfg.context.frames_max_files,
                frames_max_mb=self.cfg.context.frames_max_mb,
                frames_retention_days=self.cfg.context.frames_retention_days,
            )
        self._owns_llm = llm is None
        self._owns_asr = asr is None
        self.llm: DualModeLLM = llm or UnifiedDualModeLLM(self.cfg.llm, session_id=self.history.session_id)
        self.asr: FastASR = asr or make_asr(self.cfg.asr)
        self._custom_executor = executor is not None
        self.executor: ActionExecutor = executor or self._build_default_executor()
        self.vad: StreamingVAD = make_vad(self.cfg.vad)
        self.memory = SharedKVCacheMemory32K(self._build_system_prompt(), self.cfg.context)
        self.reflector = PostActionReflector(self.llm)
        self._frame_provider = frame_provider
        self._fresh_frame_provider = fresh_frame_provider

        self._latest_frame: ScreenFrame | None = None
        self._initial_frame_recorded: bool = False
        self._frame_seq: int = getattr(self.history, "last_frame_seq", 0)
        if self.cfg.context.restore_recent_memory and hasattr(self.history, "build_startup_digest"):
            digest = self.history.build_startup_digest()
            if digest:
                self.memory.append_user(digest, frame=None, tag="prior_memory_digest")
                self.memory.append_assistant(
                    "Understood — prior persistent computer memory loaded.",
                    tag="prior_memory_ack",
                )
        self._subscribers: set[asyncio.Queue[EngineEvent]] = set()
        self._callbacks: list[EventCallback] = []

        self._active_task: asyncio.Task[dict[str, Any]] | None = None
        self._prefill_task: asyncio.Task[None] | None = None
        self._server_len_checked: bool = False
        self._current_goal: str | None = None
        self._state: str = "idle"
        self._cancel_event = asyncio.Event()
        self._resume_event = asyncio.Event()
        self._resume_event.set()  # set = running; cleared = soft-paused while user is speaking
        self._last_reflection: ReflectionDecision | None = None
        self._started_at = time.time()
        self._tasks_processed = 0
        self._user_request_count = 0
        self._active_watch_items: list[str] = []
        self.last_action_finished_at: float = 0.0
        self._pending_partial_text: str | None = None
        self._partial_requeue_task: asyncio.Task[Any] | None = None
        self._command_queue: deque[tuple[str, str]] = deque(maxlen=8)
        self._queue_drain_task: asyncio.Task[Any] | None = None
        self._early_instant_history: set[str] = set()
        self._last_visual_seq_seen: int = -1
        self._live_stream_notes: list[str] = []
        self._live_stream_frames: list[ScreenFrame] = []
        self._live_stream_event = asyncio.Event()
        self._live_speech_event = asyncio.Event()
        self.latent_verifier = LatentStateVerifier(
            model_path=self.cfg.agent.latent_model_path or None,
            provider=self.cfg.agent.latent_provider,
            idle_unload_s=self.cfg.agent.latent_idle_unload_s,
            change_threshold=self.cfg.agent.latent_change_threshold,
        )
        self.latent_predictor = ActionLatentPredictor()
        self.pipeline = AgentPipeline(self.reflector)
        if self.cfg.agent.latent_verify_enabled and self.latent_verifier.has_onnx_model:
            self.pipeline.perception.semantic_diff_fn = self.latent_verifier.semantic_diff_score
        if self.cfg.agent.latent_verify_skip_reflector:
            self.pipeline.verification.latent_gate_fn = self._latent_reflector_gate
        self._last_step_telemetry: StepTelemetry | None = None
        is_temp_session = "pytest" in str(self.history.session_dir).lower() or "temp" in str(self.history.session_dir).lower()
        macro_path = self.cfg.agent.macro_store_path or (str(self.history.session_dir / "macros.json") if is_temp_session else None)
        traj_dir = self.cfg.agent.trajectory_dir or (str(self.history.session_dir / "trajectories") if is_temp_session else None)
        self.macro_store = MacroStore(
            macro_path,
            min_success_count=self.cfg.agent.macro_min_success_count,
        )
        self.trajectory_store = TrajectoryStore(traj_dir)
        self.scheduler = PriorityScheduler(
            session_id=self.history.session_id,
            trace_path=self.history.session_dir / "trace.jsonl",
            jepa_training_frozen=True,
        )
        self.outcome_verifier = OutcomeVerifier()
        self.orchestrator = TaskOrchestrator(
            session_id=self.history.session_id,
            trace=self.scheduler.trace,
        )
        self.data_governance = GovernedEvidenceStore(self.history.session_dir / "governed_evidence")
        self.training_gate = TrainingPromotionGate(training_enabled=False)
        self.mcp_hub = McpHub(
            session_id=self.history.session_id,
            trace=self.scheduler.trace,
            rust_bridge=getattr(self.executor, "rust_bridge", None),
        )
        self.skill_registry = SkillRegistry()
        self.layered_memory = LayeredMemoryStore()
        self.scroll_verifier = ScrollPanelVerifier()
        self.toggle_settler = DelayedToggleSettlement(self.outcome_verifier)
        self.task_stack = NestedTaskStack()
        self.experience_store = ExperienceStore()
        self.local_cli_providers = discover_local_cli_providers()
        self.live_delegator = AsyncLiveContextDelegator(self.orchestrator)
        self._active_task_envelope: Any = None

    def verify_step_outcome(
        self,
        before: ObservationSnapshot,
        after: ObservationSnapshot,
        expectation: ActionExpectation,
        *,
        task_id: str = "",
        trace_id: str = "",
        parent_span_id: str = "",
        pixel_changed: bool = False,
        pixel_mean_abs: float = 0.0,
        pixel_frac_gt10: float = 0.0,
    ) -> OutcomeResult:
        """Run Gate 2 action-conditioned 3-class verification and emit `verifier_done` trace span."""
        t0_ms = time.monotonic() * 1000.0
        result = self.outcome_verifier.verify_action_outcome(
            before,
            after,
            expectation,
            pixel_changed=pixel_changed,
            pixel_mean_abs=pixel_mean_abs,
            pixel_frac_gt10=pixel_frac_gt10,
        )
        t1_ms = time.monotonic() * 1000.0
        self.scheduler.trace.record(
            trace_id=trace_id or f"trace_{expectation.action_id}",
            session_id=self.history.session_id,
            task_id=task_id or f"task_{expectation.action_id}",
            parent_span_id=parent_span_id,
            revision=self.scheduler.current_revision,
            action_id=expectation.action_id,
            priority=PriorityClass.P3_ACTIVE_EXEC,
            input_state="Clean",
            stage="verifier_done",
            stage_start_ms=t0_ms,
            stage_end_ms=t1_ms,
            task_start_ms=t0_ms,
            failure_reason="" if result.verdict.value == "success" else result.reason,
            verification_status=result.verdict.value,
            metadata={
                "confidence": result.confidence,
                "can_auto_retry": result.can_auto_retry,
                "stale_observation": result.stale_observation,
            },
        )
        return result

    def register_and_authorize_plan(
        self,
        plan: ExecutionPlan,
        *,
        task_id: str = "",
        trace_id: str = "",
    ) -> ApprovalCheck:
        """Register and verify an immutable Gate 3 ExecutionPlan bound to session and digest."""
        reg = self.orchestrator.register_approved_plan(plan)
        if not reg.approved:
            return reg
        return self.orchestrator.authorize_plan_execution(
            plan,
            task_id=task_id,
            trace_id=trace_id,
            revision=self.scheduler.current_revision,
        )

    def route_model_tier(
        self,
        *,
        task_kind: str,
        complexity: str = "normal",
        remaining_budget_ms: int | None = None,
    ) -> RouteDecision:
        return self.orchestrator.router.route(
            task_kind=task_kind,
            complexity=complexity,
            remaining_budget_ms=remaining_budget_ms,
        )

    @property
    def session_id(self) -> str:
        return self.history.session_id

    @property
    def is_idle(self) -> bool:
        return self._state == "idle" and (self._active_task is None or self._active_task.done())

    @staticmethod
    def _annotate_pointer_marker(
        frame: ScreenFrame | None,
        step_results: list[ActionResult],
        *,
        coord_space: str = "pixel",
    ) -> tuple[ScreenFrame | None, tuple[int, int] | None]:
        return annotate_pointer_marker(frame, step_results, coord_space=coord_space)

    @staticmethod
    def _crop_pointer_roi(
        frame: ScreenFrame | None,
        marker_pt: tuple[int, int] | None,
        *,
        roi_size: int = 512,
        coord_space: str = "pixel",
    ) -> tuple[ScreenFrame | None, tuple[int, int, int, int] | None]:
        return crop_pointer_roi(frame, marker_pt, roi_size=roi_size, coord_space=coord_space)

    @staticmethod
    def _downscale_frame(frame: ScreenFrame, max_edge: int, jpeg_quality: int = 65) -> ScreenFrame:
        return downscale_frame(frame, max_edge, jpeg_quality=jpeg_quality)

    # ----------------------------------------------------------------- events
    def subscribe(self) -> asyncio.Queue[EngineEvent]:
        q: asyncio.Queue[EngineEvent] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[EngineEvent]) -> None:
        self._subscribers.discard(q)

    def on_event(self, cb: EventCallback) -> None:
        self._callbacks.append(cb)

    async def _emit(self, kind: str, **data: Any) -> None:
        ev = EngineEvent(kind, data)  # type: ignore[arg-type]
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(ev)
        for cb in list(self._callbacks):
            r = cb(ev)
            if asyncio.iscoroutine(r):
                await r

    # ------------------------------------------------------------------ state
    def status(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "uptime_s": round(time.time() - self._started_at, 1),
            "session_id": self.history.session_id,
            "history_file": str(self.history.history_path),
            "current_goal": self._current_goal,
            "tasks_processed": self._tasks_processed,
            "has_frame": self._latest_frame is not None,
            "frame_seq": self._frame_seq,
            "dialect": self.cfg.llm.dialect,
            "model": self.cfg.llm.model,
            "llm_base_url": self.cfg.llm.base_url,
            "vad_backend": self.vad.backend_name,
            "asr_mode": self.cfg.asr.mode,
            "asr_endpoint": self.cfg.asr.endpoint,
            "asr_model": self.cfg.asr.model,
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "device_target": normalize_device_target(self.cfg.agent.device_target),
            "executor": type(self.executor).__name__,
            "permissions": self._check_permissions(),
            "context": self.memory.stats(),
            "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
        }

    def _resolved_target(self) -> str:
        return normalize_device_target(self.cfg.agent.device_target)

    def _build_system_prompt(self) -> str:
        profile = str(getattr(self.cfg.agent, "prompt_profile", "full") or "full").strip().lower()
        if profile != "compact":
            return build_system_prompt(self._resolved_target())
        max_tok = int(getattr(self.cfg.context, "max_tokens", 32768) or 32768)
        win_k = max(4, int(round(max_tok / 1024)))
        return build_system_prompt(
            self._resolved_target(),
            context_window_k=win_k,
            include_watch=bool(getattr(self.cfg.agent, "proactive_screen_watch", False)),
            include_partial=bool(getattr(self.cfg.agent, "early_action_on_partial", False)),
            prompt_profile="compact",
        )

    def sync_target_prompt(self) -> bool:
        """Keep Message 0 aligned with the active resolved device target and prompt profile."""
        return self.memory.set_system_prompt(self._build_system_prompt())

    @staticmethod
    def _count_ui_anchors(context_note: str) -> tuple[int, int]:
        if not context_note:
            return (0, 0)
        uia_n = 0
        ocr_n = 0
        for ln in context_note.splitlines():
            s = ln.strip()
            if re.match(r"^\d+\.\s+\S+", s) and "@(" in s:
                uia_n += 1
            elif re.match(r"^\[O\d+\]", s) and "@(" in s:
                ocr_n += 1
        return (uia_n, ocr_n)

    @staticmethod
    def _is_point_near_grounding_hint(x: float, y: float, context_note: str, radius_px: float = 24.0) -> bool:
        if not context_note:
            return False
        for m in re.finditer(r"@\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)", context_note):
            try:
                hx, hy = float(m.group(1)), float(m.group(2))
                if math.hypot(x - hx, y - hy) <= radius_px:
                    return True
            except ValueError:
                continue
        return False

    @staticmethod
    def _goal_needs_vision(goal: str) -> bool:
        low = (goal or "").strip().lower()
        cues = (
            "颜色", "画面", "图片", "好不好看", "好看", "长什么样", "画", "圈", "截图",
            "图标", "看下", "看一下", "color", "visual", "image", "draw", "circle", "screenshot", "icon",
        )
        return any(c in low for c in cues)

    @staticmethod
    def _parse_second_look_reply(raw: str | None, out_w: int, out_h: int) -> tuple[int, int] | None:
        if not raw:
            return None
        txt = raw.strip().upper()
        if not txt or "KEEP" in txt:
            return None
        m = re.search(r"(\d{1,4})\s*[,\s]\s*(\d{1,4})", txt)
        if not m:
            return None
        u, v = int(m.group(1)), int(m.group(2))
        if 0 <= u < out_w and 0 <= v < out_h:
            return (u, v)
        return None

    async def _maybe_second_look_refine_cmd(
        self,
        cmd: ActionCommand,
        ref_frame: ScreenFrame | None,
        *,
        goal: str,
        context_note: str,
    ) -> ActionCommand:
        if not bool(getattr(self.cfg.agent, "second_look_enabled", False)):
            return cmd
        v = cmd.verb.lower()
        if v not in ("click", "double_click", "right_click"):
            return cmd
        if ref_frame is None or ref_frame.width < 1000 or self.cfg.agent.coord_space != "pixel":
            return cmd
        if "x" not in cmd.args or "y" not in cmd.args:
            return cmd
        refine_fn = getattr(self.llm, "quick_vision_refine", None)
        if not callable(refine_fn):
            return cmd
        ox, oy = float(cmd.args["x"]), float(cmd.args["y"])
        if self._is_point_near_grounding_hint(ox, oy, context_note, radius_px=24.0):
            return cmd
        zoom_frame, box = crop_second_look_roi(
            ref_frame,
            (int(round(ox)), int(round(oy))),
            crop_w=480,
            crop_h=270,
            zoom=2.0,
            coord_space="pixel",
            draw_guide=True,
        )
        if zoom_frame is None or box is None:
            return cmd
        x0, y0, x1, y1 = box
        cw, ch = max(1, x1 - x0), max(1, y1 - y0)
        gu = int(round((ox - x0) * (zoom_frame.width / float(cw))))
        gv = int(round((oy - y0) * (zoom_frame.height / float(ch))))
        prompt = (
            f"Zoomed 2x crop ({zoom_frame.width}x{zoom_frame.height}). Goal: {goal[:120]}. "
            f"Initial guess is at the hollow red ring ({gu}, {gv}). "
            "Reply ONLY 'KEEP' if centered on the target, or refined crop pixel coords 'X Y'."
        )
        timeout_s = max(0.2, float(getattr(self.cfg.agent, "second_look_timeout_ms", 900) or 900) / 1000.0)
        t0 = time.perf_counter()
        reply = await refine_fn(prompt, zoom_frame, max_tokens=32, timeout_s=timeout_s)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        uv = self._parse_second_look_reply(reply, zoom_frame.width, zoom_frame.height)
        if uv is None:
            self.history.log_metric(
                "click_grounding",
                event="second_look",
                verb=v,
                decision="keep",
                shift_px=0.0,
                elapsed_ms=elapsed_ms,
                orig_xy=[int(round(ox)), int(round(oy))],
            )
            return cmd
        nx = int(round(max(0.0, min(float(ref_frame.width - 1), x0 + uv[0] * (cw / float(zoom_frame.width))))))
        ny = int(round(max(0.0, min(float(ref_frame.height - 1), y0 + uv[1] * (ch / float(zoom_frame.height))))))
        shift = round(math.hypot(nx - ox, ny - oy), 1)
        if shift > 140.0:
            self.history.log_metric(
                "click_grounding",
                event="second_look",
                verb=v,
                decision="reject_jump",
                shift_px=shift,
                elapsed_ms=elapsed_ms,
                orig_xy=[int(round(ox)), int(round(oy))],
                refined_xy=[nx, ny],
            )
            return cmd
        new_args = dict(cmd.args)
        new_args["x"] = nx
        new_args["y"] = ny
        if v == "click" and new_args.get("button") and str(new_args["button"]).lower() != "left":
            new_raw = f"click {nx} {ny} {new_args['button']}"
        else:
            new_raw = f"{v} {nx} {ny}"
        self.history.log_metric(
            "click_grounding",
            event="second_look",
            verb=v,
            decision="refine",
            shift_px=shift,
            elapsed_ms=elapsed_ms,
            orig_xy=[int(round(ox)), int(round(oy))],
            refined_xy=[nx, ny],
        )
        return ActionCommand(verb=cmd.verb, args=new_args, raw=new_raw, emitted_at=cmd.emitted_at)

    def _build_default_executor(self) -> ActionExecutor:
        if self.cfg.agent.dry_run:
            return DryRunExecutor()
        target = self._resolved_target()
        if target == "macos":
            return MacOSExecutor(coord_space=self.cfg.agent.coord_space)
        return make_platform_executor(
            target=target,
            dry_run=False,
            coord_space=self.cfg.agent.coord_space,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    def _check_permissions(self) -> dict[str, Any]:
        target = self._resolved_target()
        if target == "macos":
            return check_macos_permissions()
        return check_platform_permissions(
            target=target,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    def _capture_native_screen(self, *, max_edge: int, jpeg_quality: int, seq: int) -> ScreenFrame:
        target = self._resolved_target()
        if target == "macos":
            return capture_macos_screen(max_edge=max_edge, jpeg_quality=jpeg_quality, seq=seq)
        return capture_platform_screen(
            target=target,
            max_edge=max_edge,
            jpeg_quality=jpeg_quality,
            seq=seq,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
            capture_mode=getattr(self.cfg.agent, "capture_mode", "primary"),
            capture_display=int(getattr(self.cfg.agent, "capture_display", 0) or 0),
        )

    @property
    def latest_frame(self) -> ScreenFrame | None:
        return self._latest_frame

    def set_mode(self, *, dry_run: bool | None = None, auto_capture_screen: bool | None = None) -> dict[str, Any]:
        if dry_run is not None:
            self.cfg.agent.dry_run = bool(dry_run)
            if not self._custom_executor:
                self.executor = self._build_default_executor()
        if auto_capture_screen is not None:
            self.cfg.agent.auto_capture_screen = bool(auto_capture_screen)
        return {
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "executor": type(self.executor).__name__,
        }

    def capture_now(self, label: str = "manual_capture") -> ScreenFrame:
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
        else:
            self._frame_seq += 1
            f = self._capture_native_screen(
                max_edge=self.cfg.agent.watch_max_edge,
                jpeg_quality=self.cfg.agent.jpeg_quality,
                seq=self._frame_seq,
            )
        saved = self.history.save_frame(f, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _notify_frame_sync(self, frame: ScreenFrame, label: str) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(
                self._emit(
                    "frame.captured",
                    seq=frame.seq,
                    width=frame.width,
                    height=frame.height,
                    label=label,
                    saved_path=frame.saved_path,
                )
            )
        except RuntimeError:
            pass

    def update_frame(
        self,
        jpeg_bytes: bytes,
        width: int,
        height: int,
        *,
        mime_type: str = "image/jpeg",
        label: str = "screen",
    ) -> ScreenFrame:
        self._frame_seq += 1
        raw_frame = ScreenFrame(
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height,
            seq=self._frame_seq,
            mime_type=mime_type,
        )
        saved = self.history.save_frame(raw_frame, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _capture_if_enabled(self, label: str) -> ScreenFrame | None:
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
            saved = self.history.save_frame(f, label=label)
            self._latest_frame = saved
            self._notify_frame_sync(saved, label)
            return saved
        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = self._capture_native_screen(
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved
            except Exception:
                return self._latest_frame
        return self._latest_frame

    def _store_captured_frame(self, frame: ScreenFrame, label: str) -> ScreenFrame:
        """Sequence, archive, and publish a frame obtained from a pull/fresh capture source."""
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=frame.jpeg_bytes,
            width=frame.width,
            height=frame.height,
            seq=self._frame_seq,
            ts=frame.ts,
            mime_type=frame.mime_type,
            bounds=frame.bounds,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    async def _capture_post_action_frame(
        self,
        label: str,
        *,
        fresh_after: float,
    ) -> tuple[ScreenFrame | None, bool]:
        """Obtain a post-action confirmation frame that is guaranteed to postdate `fresh_after`.

        The streaming ScreenCaptureKit path can lag behind an action by up to ~2s (emission throttle,
        change-gated emit, heartbeat), and cached "latest frame" providers keep returning pre-action
        bytes/seq. Pulling a fresh frame (on-demand app capture, or waiting for a frame with a newer
        timestamp) prevents the model from verifying a toggle action against an old screenshot.
        Returns `(frame, is_fresh)` where `is_fresh=False` marks a timeout fallback.
        """
        if self._fresh_frame_provider is not None:
            try:
                cand = self._fresh_frame_provider(self._frame_seq + 1)
                if inspect.isawaitable(cand):
                    cand = await cand
                if cand is not None and cand.ts > fresh_after:
                    return self._store_captured_frame(cand, label), True
            except Exception as exc:
                print(f"[SCREEN] Fresh post-action capture failed ({label}): {exc}", flush=True)

        if self._frame_provider is not None:
            timeout_s = max(0.0, self.cfg.agent.post_action_fresh_timeout_ms / 1000.0)
            deadline = time.monotonic() + timeout_s
            last: ScreenFrame | None = None
            while True:
                try:
                    cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                except Exception:
                    cand = None
                if cand is not None:
                    last = cand
                    if cand.ts > fresh_after:
                        return self._store_captured_frame(cand, label), True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(0.04, remaining))
            if last is not None:
                return self._store_captured_frame(last, label), False

        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = await asyncio.to_thread(
                    self._capture_native_screen,
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved, True
            except Exception:
                return self._latest_frame, False
        return self._latest_frame, True

    # ----------------------------------------------------------------- intake
    async def feed_audio_pcm(self, pcm16: bytes, sample_rate: int | None = None) -> list[dict[str, Any]]:
        return await feed_vad_pcm(self, pcm16, sample_rate=sample_rate)

    async def flush_audio(self, sample_rate: int | None = None) -> list[dict[str, Any]]:
        return await flush_vad_audio(self, sample_rate=sample_rate)

    def set_soft_pause(self, paused: bool) -> None:
        """Pause/resume action dispatch immediately when user starts speaking (barge-in) without losing KV cache."""
        if paused:
            self._resume_event.clear()
        else:
            self._resume_event.set()

    def _drop_queued_partial(self) -> None:
        """Forget a queued partial and cancel its re-submission if that has not started a run yet."""
        self._pending_partial_text = None
        task = self._partial_requeue_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def stop_current(self, reason: str = "user_stop") -> None:
        active_env = self._active_task_envelope
        self.scheduler.trigger_p0_cancel(
            reason=reason,
            task_id=getattr(active_env, "task_id", "") if active_env else "",
            trace_id=getattr(active_env, "trace_id", "") if active_env else "",
        )
        self._cancel_event.set()
        self._resume_event.set()  # unblock any paused worker so cancellation finishes immediately
        self._drop_queued_partial()
        task = self._active_task
        if task is not None and not task.done():
            self._state = "stopping"
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._active_task = None
        self._current_goal = None
        if reason in ("user_esc", "user_stop", "shutdown") or reason.startswith(("nack:", "revoked", "voice_revoke")):
            self._active_watch_items.clear()
            self._command_queue.clear()
            if self._queue_drain_task is not None and not self._queue_drain_task.done():
                self._queue_drain_task.cancel()
                self._queue_drain_task = None
        self._state = "idle"
        self._cancel_event.clear()
        self.last_action_finished_at = time.monotonic()
        if reason in ("user_esc", "user_stop") or reason.startswith("nack:"):
            self.memory.append_user(
                f"[USER STOPPED TASK ({reason})] The user explicitly cancelled the previous task. Do NOT resume, retry, or repeat it.",
                frame=None,
                tag="user_cancelled_notice",
            )
            self.memory.append_assistant("Understood — stopped and will not resume the cancelled task.", tag="user_cancelled_ack")
        await self._emit("task.stopped", reason=reason)

    @staticmethod
    def is_pure_stop_command(text: str) -> bool:
        """True only for explicit standalone abort/cancel utterances (never media pause/play)."""
        return bool(_PURE_STOP_COMMAND_RE.fullmatch((text or "").strip()))

    @property
    def queued_command_count(self) -> int:
        return len(self._command_queue)

    async def submit_text(
        self,
        text: str,
        *,
        source: str = "text",
        wait: bool = True,
        interrupt: bool | None = None,
    ) -> dict[str, Any]:
        goal = text.strip()
        if not goal:
            raise ValueError("empty input text")

        active_running = (
            self._active_task is not None
            and not self._active_task.done()
            and self._state == "running"
        )
        t_in0 = time.monotonic() * 1000.0
        decision = self.scheduler.arbitrate_incoming(
            goal=goal,
            source=source,
            active_running=active_running,
            is_stop=self.is_pure_stop_command(goal) if active_running else False,
            interrupt=interrupt,
            stalled_s=(time.monotonic() - float(getattr(self, "_last_progress_at", time.monotonic()))) if active_running else 0.0,
            queue_enabled=bool(self.cfg.agent.queue_commands_while_running and not wait),
        )
        if active_running:
            if decision == "cancel":
                await self.stop_current(reason="voice_revoke")
                return {"status": "stopped", "goal": goal, "source": source, "reason": "voice_revoke"}
            if decision == "supersede":
                stalled_s = time.monotonic() - float(getattr(self, "_last_progress_at", time.monotonic()))
                if stalled_s >= 22.0:
                    print(f"[WATCHDOG] Active task stalled for {stalled_s:.1f}s; preempting for {goal!r}", flush=True)
                    await self.stop_current(reason="stalled_watchdog")
                active_running = False
            elif decision == "queue":
                self._command_queue.append((goal, source))
                depth = len(self._command_queue)
                print(f"[QUEUE] Queued follow-up command (#{depth}): {goal!r}", flush=True)
                await self._emit("input.queued", source=source, text=goal, queue_depth=depth)
                return {"status": "queued", "goal": goal, "source": source, "queue_depth": depth}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        if self._active_task is not None and not self._active_task.done():
            await self.stop_current(reason="superseded_by_new_input")

        self._cancel_event.clear()
        self._resume_event.set()
        self._drop_queued_partial()
        self._early_instant_history.clear()
        self._live_stream_notes.clear()
        self._live_stream_frames.clear()
        self._live_stream_event.clear()
        self._live_speech_event.clear()
        self._current_goal = goal
        self._state = "running"
        self._last_progress_at = time.monotonic()
        env = self.scheduler.begin_foreground_task(
            goal=goal,
            source=source,
            priority=PriorityClass.P1_USER_NEW,
        )
        self._active_task_envelope = env
        in_span = self.scheduler.trace.record(
            trace_id=env.trace_id,
            session_id=self.session_id,
            task_id=env.task_id,
            revision=env.revision,
            priority=PriorityClass.P1_USER_NEW,
            stage="input_received",
            stage_start_ms=t_in0,
            task_start_ms=t_in0,
            metadata={"source": source},
        )
        self.scheduler.trace.record(
            trace_id=env.trace_id,
            session_id=self.session_id,
            task_id=env.task_id,
            revision=env.revision,
            priority=PriorityClass.P1_USER_NEW,
            stage="scheduler_arbitrated",
            stage_start_ms=in_span["stage_end_monotonic_ms"],
            task_start_ms=t_in0,
            parent_span_id=in_span["span_id"],
            metadata={"decision": decision},
        )
        self.history.log_user_input(goal, source=source)
        await self._emit("input.accepted", source=source, text=goal)
        self._active_task = asyncio.create_task(self._run_goal(goal, source=source))
        if wait:
            return await self._active_task
        return {"status": "started", "goal": goal, "source": source}

    async def submit_partial_speech(
        self,
        partial_text: str,
        *,
        wait: bool = False,
        allow_instant_match: bool = True,
    ) -> dict[str, Any]:
        return await run_partial_speech_step(
            self,
            partial_text,
            wait=wait,
            allow_instant_match=allow_instant_match,
        )

    def _ingest_live_frame(self, frame: ScreenFrame, *, label: str) -> ScreenFrame:
        """Downscale, deduplicate, sequence, and archive a live stream frame consistently."""
        compact = self._downscale_frame(frame, self.cfg.agent.watch_max_edge)
        if self._latest_frame is not None and compact.jpeg_bytes == self._latest_frame.jpeg_bytes:
            return self._latest_frame
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=compact.jpeg_bytes,
            width=compact.width,
            height=compact.height,
            seq=self._frame_seq,
            ts=compact.ts,
            mime_type=compact.mime_type,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        return saved

    def _drain_live_frames(self, *, label: str, min_ts: float | None = None) -> list[ScreenFrame]:
        """Archive and return all distinct queued live frames in chronological order."""
        if not self._live_stream_frames:
            return []
        raw_list = list(self._live_stream_frames)
        self._live_stream_frames.clear()
        if min_ts is not None:
            raw_list = [raw for raw in raw_list if raw.ts >= min_ts]
        archived: list[ScreenFrame] = []
        for raw in raw_list:
            prev_seq = self._frame_seq
            saved = self._ingest_live_frame(raw, label=label)
            if saved.seq != prev_seq or not archived:
                if not archived or saved.seq != archived[-1].seq:
                    archived.append(saved)
        return archived

    @classmethod
    def _sample_motion_frames(
        cls,
        frames: list[ScreenFrame],
        max_frames: int = 5,
    ) -> tuple[ScreenFrame | None, list[ScreenFrame]]:
        return sample_motion_frames(frames, max_frames=max_frames)

    def push_live_stream_update(
        self,
        *,
        speech: str | None = None,
        frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
    ) -> None:
        """Feed live incremental speech or visual screen changes directly into an active inference loop."""
        updated = False
        if speech and speech.strip():
            self._live_stream_notes.append(f"Live partial speech: {speech.strip()}")
            self._live_speech_event.set()
            updated = True
        if frame is not None:
            if not self._live_stream_frames or frame.jpeg_bytes != self._live_stream_frames[-1].jpeg_bytes:
                self._live_stream_frames.append(frame)
                if len(self._live_stream_frames) > 24:
                    self._live_stream_frames = self._live_stream_frames[-24:]
            if change_ratio > 0:
                self._live_stream_notes.append(f"Live screen changed ({change_ratio * 100:.1f}%, seq={frame.seq})")
            updated = True
        if len(self._live_stream_notes) > 8:
            self._live_stream_notes = self._live_stream_notes[-8:]
        if updated:
            self._live_stream_event.set()

    async def submit_screen_watch(
        self,
        frame: ScreenFrame,
        *,
        change_ratio: float = 0.0,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Proactively inspect a significant screen change ONLY when idle and user is silent."""
        if not self.is_idle or self.vad.in_speech:
            return {"status": "skipped", "reason": "busy_or_speaking"}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None

        self._cancel_event.clear()
        self._resume_event.set()
        self._current_goal = "[proactive screen watch]"
        self._state = "watching"
        self._active_task = asyncio.create_task(
            self._run_goal(
                "Observe screen change and assist proactively only if needed",
                source="screen_watch",
                proactive_watch=True,
                watch_frame=frame,
                change_ratio=change_ratio,
            )
        )
        if wait:
            return await self._active_task
        return {"status": "watching", "change_ratio": round(change_ratio, 4)}

    def _schedule_background_prefill(self) -> None:
        """After model output finishes & window rolled over, warm-prefill the new compacted prefix in background."""
        if not self.cfg.context.prefill_on_rollover or not self.memory.needs_prefill:
            return
        if not hasattr(self.llm, "prefill_cache"):
            return
        if getattr(self.llm, "supports_prefill_cache", True) is False:
            self.memory.clear_needs_prefill()
            return
        if self._prefill_task is not None and not self._prefill_task.done():
            return

        async def _run_prefill() -> None:
            try:
                msgs = self.memory.messages()
                elapsed_ms = float(await self.llm.prefill_cache(msgs) or 0.0)  # type: ignore[attr-defined]
                if elapsed_ms <= 0.0:
                    self.memory.clear_needs_prefill()
                    return
                self.memory.mark_prefilled(elapsed_ms)
                st = self.memory.stats()
                print(
                    f"[PREFILL] Warmed rolled-over prefix ({st['estimated_tokens']} est tokens, "
                    f"epoch={st['prefix_epoch']}) in {elapsed_ms:.1f}ms",
                    flush=True,
                )
                await self._emit("context.prefilled", elapsed_ms=round(elapsed_ms, 1), **st)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}" if str(exc).strip() else type(exc).__name__
                print(f"[PREFILL WARN] {err_msg}", flush=True)

        self._prefill_task = asyncio.create_task(_run_prefill())

    def _latent_reflector_gate(
        self,
        pre_frame: ScreenFrame | None,
        post_frame: ScreenFrame | None,
        action_results: list[ActionResult],
    ) -> bool:
        if pre_frame is None or post_frame is None:
            return True
        if any(r.command.verb == "done" for r in action_results):
            return True
        focus_xy = self._extract_last_focus_norm(action_results, post_frame)
        delta, z_pre, z_post = self.latent_verifier.compare_frames_with_embeddings(
            pre_frame.jpeg_bytes,
            post_frame.jpeg_bytes,
            focus_norm_xy=focus_xy,
        )
        # 若本地迷你 JEPA 世界模型已训练且实际画面与预期偏离超过标定阈值，强制触发 Reflector 纠偏
        if (
            self.latent_predictor.is_available
            and z_pre is not None
            and z_post is not None
            and action_results
        ):
            surprise = self.latent_predictor.compute_surprise(
                z_pre,
                action_results[-1].command.raw,
                z_post,
                frame_w=float(post_frame.width),
                frame_h=float(post_frame.height),
            )
            threshold = max(0.005, float(getattr(self.cfg.agent, "jepa_surprise_threshold", 0.03)))
            if surprise is not None and surprise > threshold:
                # G2 cross-layout OOD guard: if the clicked 3x3 local DINOv2 patch clearly flipped
                # (>=3x stronger than global drift) while the global scene stayed calm (<0.03),
                # suppress false-positive Reflector triggers on unseen UI layouts.
                if (
                    delta.local_distance is not None
                    and delta.local_distance >= 0.012
                    and delta.local_distance >= delta.global_distance * 3.0
                    and delta.global_distance < 0.03
                ):
                    print(
                        f"[JEPA-GATE] OOD-suppressed surprise={surprise:.4f} (th={threshold:.3f}) "
                        f"local={delta.local_distance:.4f} global={delta.global_distance:.4f}",
                        flush=True,
                    )
                else:
                    return True
        # 语义变化清晰时返回 False 允许跳过慢速 Reflector；变化微弱时返回 True 触发反思纠偏
        return not delta.meaningful_change

    @staticmethod
    def _last_real_gui_result(results: list[ActionResult]) -> ActionResult | None:
        """Return the last executed real GUI action (filtering done/noop/say/look/wait/escalate/overlay)."""
        for r in reversed(results):
            verb = (r.command.verb or "").strip().lower()
            if verb and verb not in _NON_GUI_TRAJECTORY_VERBS:
                return r
        return None

    async def _record_step_trajectory(
        self,
        *,
        goal: str,
        step: int,
        pre_frame: ScreenFrame | None,
        post_frame: ScreenFrame | None,
        step_results: list[ActionResult],
    ) -> bool:
        if (
            not self.cfg.agent.trajectory_collect_enabled
            or not self.cfg.agent.latent_verify_enabled
            or pre_frame is None
            or post_frame is None
        ):
            return False
        gui_act = self._last_real_gui_result(step_results)
        if gui_act is None:
            return False
        focus_xy = self._extract_last_focus_norm([gui_act], post_frame)
        try:
            latent_delta, z_pre, z_post = await asyncio.to_thread(
                self.latent_verifier.compare_frames_with_embeddings,
                pre_frame.jpeg_bytes,
                post_frame.jpeg_bytes,
                focus_norm_xy=focus_xy,
            )
            if z_pre is None or z_post is None:
                return False
            patch_pair = getattr(self.latent_verifier, "last_focus_patch_pair", None)
            sid = await asyncio.to_thread(
                self.trajectory_store.record_transition,
                goal=goal,
                step=step,
                action_raw=gui_act.command.raw,
                ok=gui_act.ok,
                pre_vec=z_pre,
                post_vec=z_post,
                effective_distance=latent_delta.effective_distance,
                backend=latent_delta.backend,
                pre_patch_vec=patch_pair[0] if patch_pair else None,
                post_patch_vec=patch_pair[1] if patch_pair else None,
            )
            return sid is not None
        except Exception:
            return False

    def _extract_last_focus_norm(
        self,
        action_results: list[ActionResult],
        frame: ScreenFrame | None,
    ) -> tuple[float, float] | None:
        if frame is None:
            return None
        for r in reversed(action_results):
            args = r.command.args
            if "x" in args and "y" in args:
                try:
                    x = float(args["x"])
                    y = float(args["y"])
                except (TypeError, ValueError):
                    continue
                if self.cfg.agent.coord_space == "pixel":
                    return (x / max(1, frame.width), y / max(1, frame.height))
                return (x / 1000.0, y / 1000.0)
        return None

    @staticmethod
    def _visual_diff_ratio(prev_jpg: bytes | None, curr_jpg: bytes) -> float:
        return visual_diff_ratio(prev_jpg, curr_jpg)

    # ------------------------------------------------------------ core loop
    async def _run_goal(
        self,
        goal: str,
        *,
        source: str,
        proactive_watch: bool = False,
        watch_frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
        early_partial: bool = False,
    ) -> dict[str, Any]:
        # Short utterances often reach final ASR without an intermediate partial.
        # Use the same clear grammar without needing a frame or model request.
        instant_clear = None if proactive_watch or early_partial else match_instant_clear(goal)
        if not instant_clear and not self._server_len_checked:
            self._server_len_checked = True
            if hasattr(self.llm, "detect_max_model_len"):
                srv_len = await self.llm.detect_max_model_len()  # type: ignore[attr-defined]
                eff = self.memory.set_server_max_model_len(srv_len)
                if srv_len is not None:
                    print(
                        f"[CONTEXT] Configured={self.cfg.context.max_tokens}, "
                        f"server_max_model_len={srv_len} -> effective_window={eff}",
                        flush=True,
                    )

        final_status = "max_steps"
        acted_any = (not proactive_watch) and (not early_partial)
        pending_traj_tasks: list[asyncio.Task[Any]] = []
        step = 0
        all_steps: list[dict[str, Any]] = []
        try:
            if not proactive_watch and not early_partial:
                self._tasks_processed += 1
                self._user_request_count += 1
                await self._emit("task.started", goal=goal, source=source)

            # Phase 2 (#5) + LL-0.9 Phase 1 P0: zero-LLM deterministic local fast-lane with verification & trace
            if (
                self.cfg.agent.local_fast_lane_enabled
                and not proactive_watch
                and not early_partial
                and not instant_clear
            ):
                t_intent0 = time.perf_counter()
                fast_cmds = match_local_fast_lane(goal, target=self._resolved_target())
                intent_ready_ms = (time.perf_counter() - t_intent0) * 1000.0
                if fast_cmds:
                    from ..actions.local_fast_ops import (
                        VerificationResult,
                        open_recent_project as _open_recent_project,
                        switch_to_window as _switch_to_window,
                        verify_app_opened as _verify_app_opened,
                    )

                    fast_results: list[ActionResult] = []
                    fast_ok = True
                    verification: VerificationResult | None = None
                    t_disp0 = time.perf_counter()
                    for cmd in fast_cmds:
                        if self._cancel_event.is_set():
                            fast_ok = False
                            break
                        await self._emit("action.emit", step=1, raw=cmd.raw, verb=cmd.verb, args=cmd.args)
                        if cmd.verb == "switch_window":
                            win_q = str(cmd.args.get("target", "__prev__"))
                            t_op0 = time.perf_counter()
                            win_hit, ver = await asyncio.to_thread(
                                _switch_to_window,
                                win_q,
                                dry_run=bool(self.cfg.agent.dry_run),
                            )
                            verification = ver
                            ok_flag = ver.status in ("Verified", "SentNotVerified")
                            res = ActionResult(
                                command=cmd,
                                ok=ok_flag,
                                error=None if ok_flag else ver.detail,
                                simulated=bool(self.cfg.agent.dry_run),
                                elapsed_ms=(time.perf_counter() - t_op0) * 1000.0,
                            )
                            fast_results.append(res)
                            await self._emit("action.result", step=1, **res.to_dict())
                            reply_msg = ver.detail if win_hit is not None or ver.status != "Verified" else f"已切换到窗口。"
                            await self._emit("assistant.reply", step=1, source="fast_lane", text=reply_msg)
                            if not ok_flag:
                                fast_ok = False
                                break
                            continue
                        if cmd.verb == "open_recent_project":
                            proj_q = str(cmd.args.get("query", "__latest__"))
                            t_op0 = time.perf_counter()
                            proj_res, ver = await asyncio.to_thread(
                                _open_recent_project,
                                proj_q,
                                dry_run=bool(self.cfg.agent.dry_run),
                            )
                            verification = ver
                            ok_flag = ver.status in ("Verified", "SentNotVerified")
                            res = ActionResult(
                                command=cmd,
                                ok=ok_flag,
                                error=None if ok_flag else ver.detail,
                                simulated=bool(self.cfg.agent.dry_run),
                                elapsed_ms=(time.perf_counter() - t_op0) * 1000.0,
                            )
                            fast_results.append(res)
                            await self._emit("action.result", step=1, **res.to_dict())
                            if proj_res.action == "open" and proj_res.chosen is not None:
                                reply_msg = (
                                    f"已打开《{proj_res.chosen.name}》，现在可以继续。"
                                    if ver.status == "Verified"
                                    else f"已尝试打开《{proj_res.chosen.name}》，尚未确认窗口完全就绪。"
                                )
                            else:
                                reply_msg = proj_res.message or ver.detail
                            await self._emit("assistant.reply", step=1, source="fast_lane", text=reply_msg)
                            if not ok_flag:
                                fast_ok = False
                                break
                            continue

                        res = await self.pipeline.execution.execute_command(self.executor, cmd, self._latest_frame)
                        fast_results.append(res)
                        await self._emit("action.result", step=1, **res.to_dict())
                        if cmd.verb == "say" and str(cmd.args.get("text", "")).strip():
                            await self._emit("assistant.reply", step=1, source="fast_lane", text=str(cmd.args["text"]).strip())
                            verification = VerificationResult(status="Verified", detail="已播报回复")
                        elif cmd.verb == "open_app" and res.ok and not res.simulated:
                            verification = await asyncio.to_thread(
                                _verify_app_opened,
                                str(cmd.args.get("text", "")),
                                timeout_ms=1200,
                                dry_run=bool(self.cfg.agent.dry_run),
                            )
                        if not res.ok:
                            fast_ok = False
                            break
                    action_dispatched_ms = (time.perf_counter() - t_disp0) * 1000.0
                    if fast_ok:
                        raw_summary = "\n".join(c.raw for c in fast_cmds)
                        self.history.log_actions(1, raw_summary, fast_results)
                        evicted = self.memory.append_user(
                            f"[MODE: FAST_LANE]\nUser request: {goal}",
                            frame=None,
                            tag="local_fast_lane",
                        )
                        if evicted:
                            st = self.memory.stats()
                            self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                        self.memory.append_assistant(raw_summary, tag="local_fast_lane_reply")
                        final_status = "completed"
                        ver_dict = verification.to_dict() if verification is not None else {"status": "Verified", "detail": "ok", "elapsed_ms": 0.0}
                        await self._emit(
                            "trace.fast_lane",
                            goal=goal,
                            intent_ready_ms=round(intent_ready_ms, 2),
                            action_dispatched_ms=round(action_dispatched_ms, 2),
                            verification=ver_dict,
                        )
                        print(
                            f"[FAST LANE] 0-LLM executed {raw_summary!r} for {goal!r} "
                            f"(verify={ver_dict['status']}, {action_dispatched_ms:.1f}ms)",
                            flush=True,
                        )
                        await self._emit(
                            "task.completed",
                            status="completed",
                            goal=goal,
                            total_steps=1,
                            fast_lane=True,
                            verification=ver_dict,
                        )
                        return {
                            "status": "completed",
                            "goal": goal,
                            "total_steps": 1,
                            "fast_lane": True,
                            "verification": ver_dict,
                            "history_file": str(self.history.history_path),
                            "steps": [{"step": 1, "actions": [r.to_dict() for r in fast_results]}],
                            "last_reflection": None,
                            "context": self.memory.stats(),
                        }

            # Zero-screenshot / zero-UIA ultra-fast streaming Q&A lane for pure knowledge/chat questions
            if (
                not proactive_watch
                and not early_partial
                and not instant_clear
                and self.cfg.agent.local_fast_lane_enabled
                and _is_pure_chat_query(goal)
                and hasattr(self.llm, "stream_fast_action")
            ):
                chat_msgs = [
                    {
                        "role": "system",
                        "content": (
                            "你是桌面实时语音助手“鱼鱼”。直接用简洁口语化的中文回答主人问题（1到3句话，不要使用Markdown和多余格式，不要输出动作命令）。"
                        ),
                    },
                    {"role": "user", "content": goal},
                ]
                buf = ""
                last_emit_len = 0
                try:
                    async for delta in self.llm.stream_fast_action(chat_msgs):
                        self._last_progress_at = time.monotonic()
                        if self._cancel_event.is_set():
                            break
                        buf += delta
                        clean_buf = buf.strip()
                        if clean_buf and (len(clean_buf) - last_emit_len >= 6 or delta.endswith(("。", "！", "？", "，", "\n"))):
                            last_emit_len = len(clean_buf)
                            await self._emit("assistant.reply", step=1, source="fast_chat", text=clean_buf, streaming=True)
                    reply_text = buf.strip()
                    if reply_text and not self._cancel_event.is_set():
                        # Strip accidental say "..." wrapper if model emitted action syntax
                        m_wrap = re.match(r'^say\s+"((?:[^"\\]|\\.)*)"', reply_text)
                        if m_wrap:
                            reply_text = m_wrap.group(1)
                        say_cmd = ActionCommand(verb="say", args={"text": reply_text}, raw=f'say "{reply_text}"')
                        await self._emit("action.emit", step=1, raw=say_cmd.raw, verb="say", args=say_cmd.args)
                        res = await self.pipeline.execution.execute_command(self.executor, say_cmd, None)
                        await self._emit("action.result", step=1, **res.to_dict())
                        await self._emit("assistant.reply", step=1, source="fast_chat", text=reply_text)
                        self.history.log_actions(1, say_cmd.raw, [res], ttft_ms=self.llm.last_ttft_ms)
                        self.memory.append_user(f"[MODE: FAST_CHAT]\nUser request: {goal}", frame=None, tag="fast_chat")
                        self.memory.append_assistant(say_cmd.raw, tag="fast_chat_reply")
                        final_status = "completed"
                        ttft_v = self.llm.last_ttft_ms
                        print(f"[FAST CHAT] ttft={ttft_v:.0f}ms -> {reply_text[:60]!r}" if ttft_v else f"[FAST CHAT] -> {reply_text[:60]!r}", flush=True)
                        await self._emit("task.completed", status="completed", goal=goal, total_steps=1, fast_lane=True)
                        return {
                            "status": "completed",
                            "goal": goal,
                            "total_steps": 1,
                            "fast_lane": True,
                            "history_file": str(self.history.history_path),
                            "steps": [{"step": 1, "actions": [res.to_dict()]}],
                            "last_reflection": None,
                            "context": self.memory.stats(),
                        }
                except Exception as exc_chat:
                    print(f"[FAST CHAT FALLBACK] {exc_chat}", flush=True)

            # LL-0.9 Phase 4 P1: verified Skill Engine replay with preconditions, postconditions & safe fallback
            if (
                self.cfg.agent.macro_replay_enabled
                and not proactive_watch
                and not early_partial
                and not instant_clear
            ):
                cur_fg = None
                if hasattr(self.executor, "foreground_window_title"):
                    try:
                        cur_fg = self.executor.foreground_window_title()  # type: ignore[attr-defined]
                    except Exception:
                        cur_fg = None
                cur_size = (
                    (int(self._latest_frame.width), int(self._latest_frame.height))
                    if self._latest_frame is not None
                    else None
                )
                candidate_skill = self.macro_store.match(goal)
                if candidate_skill is not None:
                    pre_ok, pre_reason = self.macro_store.check_preconditions(
                        candidate_skill,
                        foreground_title=cur_fg,
                        frame_size=cur_size,
                    )
                    if not pre_ok:
                        await self._emit(
                            "skill.rejected",
                            goal=goal,
                            skill_version=candidate_skill.skill_version,
                            reason=pre_reason,
                        )
                    else:
                        replay_cmds = self.macro_store.parse_commands(candidate_skill)
                        if replay_cmds:
                            from ..actions.local_fast_ops import verify_app_opened as _verify_app_opened

                            replay_results: list[ActionResult] = []
                            replay_ok = True
                            fail_reason = ""
                            for cmd in replay_cmds:
                                if self._cancel_event.is_set():
                                    replay_ok = False
                                    fail_reason = "cancelled"
                                    break
                                await self._emit("action.emit", step=1, raw=cmd.raw, verb=cmd.verb, args=cmd.args)
                                res = await self.pipeline.execution.execute_command(self.executor, cmd, self._latest_frame)
                                replay_results.append(res)
                                await self._emit("action.result", step=1, **res.to_dict())
                                if not res.ok:
                                    replay_ok = False
                                    fail_reason = str(res.error or "action_failed")
                                    break
                            ver_dict = {"status": "Verified", "detail": "ok", "elapsed_ms": 0.0}
                            exp_app = str(candidate_skill.postconditions.get("expected_app") or "").strip()
                            if replay_ok and exp_app and not any(r.simulated for r in replay_results):
                                ver = await asyncio.to_thread(
                                    _verify_app_opened,
                                    exp_app,
                                    timeout_ms=1200,
                                    dry_run=bool(self.cfg.agent.dry_run),
                                )
                                ver_dict = ver.to_dict()
                                if ver.status == "Failed":
                                    replay_ok = False
                                    fail_reason = ver.detail
                            if replay_ok:
                                final_status = "completed"
                                self.macro_store.record_success(
                                    goal,
                                    replay_results,
                                    verified=True,
                                    app_identity=cur_fg or candidate_skill.app_identity,
                                    frame_size=cur_size,
                                )
                                await self._emit(
                                    "task.completed",
                                    status="completed",
                                    goal=goal,
                                    total_steps=1,
                                    replayed_macro=True,
                                    skill_version=candidate_skill.skill_version,
                                    verification=ver_dict,
                                )
                                return {
                                    "status": "completed",
                                    "goal": goal,
                                    "total_steps": 1,
                                    "replayed_macro": True,
                                    "skill_version": candidate_skill.skill_version,
                                    "verification": ver_dict,
                                    "history_file": str(self.history.history_path),
                                    "steps": [{"step": 1, "actions": [r.to_dict() for r in replay_results]}],
                                    "last_reflection": None,
                                    "context": self.memory.stats(),
                                }
                            self.macro_store.record_failure(candidate_skill.goal_key, reason=fail_reason)

            # Capture/prepare initial screenshot for this turn
            if instant_clear:
                initial_frame = None
            elif proactive_watch and watch_frame is not None:
                compact = self._downscale_frame(watch_frame, self.cfg.agent.watch_max_edge)
                self._frame_seq += 1
                compact = ScreenFrame(
                    jpeg_bytes=compact.jpeg_bytes,
                    width=compact.width,
                    height=compact.height,
                    seq=self._frame_seq,
                    ts=compact.ts,
                    mime_type=compact.mime_type,
                )
                initial_frame = self.history.save_frame(compact, label="watch")
                self._latest_frame = initial_frame
            elif early_partial:
                # Reuse the fresh cached frame (< 3.0s old) for zero synchronous capture latency and 100% KV-cache hit!
                # Only refresh when no frame exists yet or the cached frame is stale.
                fresh_needed = (
                    self._latest_frame is None
                    or (time.time() - self._latest_frame.ts) >= 3.0
                )
                initial_frame = self._latest_frame if not fresh_needed else await asyncio.to_thread(self._capture_if_enabled, "initial")
            elif self._frame_provider is not None or self.cfg.agent.auto_capture_screen or self._latest_frame is None:
                # If the user just had a fresh frame recorded (< 2.0s ago, e.g. from partial speech or live stream)
                # and the screen has NOT visually changed, reuse it to hit 100% KV cache without re-uploading a 200KB JPEG.
                if (
                    source == "voice"
                    and self._latest_frame is not None
                    and self._last_visual_seq_seen == self._latest_frame.seq
                    and (time.time() - self._latest_frame.ts) < 2.0
                    and self._frame_provider is not None
                ):
                    cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                    if cand is not None and self._visual_diff_ratio(self._latest_frame.jpeg_bytes, cand.jpeg_bytes) < 0.015:
                        initial_frame = self._latest_frame
                    else:
                        initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
                else:
                    initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
            else:
                initial_frame = self._latest_frame

            burst_steps = 0
            burst_action_results: list[ActionResult] = []
            any_gui_executed_in_task = False
            any_overlay_executed_in_task = False
            active_plan = ""
            recalled_history = ""
            pending_fast_frame: ScreenFrame | None = None
            pending_roi_frame: ScreenFrame | None = None
            pending_roi_box: tuple[int, int, int, int] | None = None
            pending_fast_summary = ""
            post_action_stale_note = ""
            recent_signatures: list[str] = []
            consecutive_waits = 0
            from_reflect = False
            force_vision_next = False
            post_think_frames: list[ScreenFrame] = []
            all_executed_results: list[ActionResult] = []
            last_clean_frame: ScreenFrame | None = initial_frame

            def _detect_cycle(sigs: list[str]) -> int:
                return self.pipeline.planner.detect_cycle(sigs)

            while step < self.cfg.agent.max_steps_per_task:
                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break
                step += 1
                burst_steps += 1

                # ============================================================
                # (a) FAST NO-COT ACTION PHASE (Closed Loop):
                #     Appends a user turn onto the shared append-only 128K memory
                #     -> 100% KV-cache prefix hit in the `chat` tree.
                #     Streams tokens & executes actions line-by-line immediately,
                #     then receives the updated screenshot directly until it
                #     stops outputting actions (`done`/`noop`/empty) or hits
                #     `fast_burst_max_steps`!
                # ============================================================
                attach_frame: ScreenFrame | None = None
                attach_extra_frames: list[ScreenFrame] = []
                had_live_motion = False
                pin_turn = False

                def _res_note(fr: ScreenFrame | None) -> str:
                    t_p0 = time.perf_counter()
                    note = self.pipeline.perception.build_frame_context(
                        fr,
                        coord_space=self.cfg.agent.coord_space,
                        target=self._resolved_target(),
                        uia_first=bool(getattr(self.cfg.agent, "uia_first", False)),
                        uia_max_elements=int(getattr(self.cfg.agent, "uia_max_elements", 24)),
                        uia_max_depth=int(getattr(self.cfg.agent, "uia_max_depth", 10)),
                        uia_timeout_ms=int(getattr(self.cfg.agent, "uia_timeout_ms", 150)),
                    )
                    if self._last_step_telemetry is not None:
                        self._last_step_telemetry.perception_ms += (time.perf_counter() - t_p0) * 1000.0
                    step_context_note = note
                    return note

                self._last_step_telemetry = StepTelemetry(step=step)
                step_context_note = ""
                tree_only_step = False
                step_pre_frame: ScreenFrame | None = last_clean_frame or initial_frame

                if step == 1 and instant_clear:
                    fast_user_text = f"[MODE: FAST_ACTION]\nUser request ({source}): {goal}"
                elif step == 1 and early_partial:
                    attach_frame = initial_frame
                    pin_turn = False
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: partial_speech (live streaming audio + screen — user is still speaking)\n"
                        f"Partial utterance so far: {goal}\n"
                        f"{_res_note(attach_frame)}"
                        "Evaluate the live partial speech together with the current screen and ongoing conversation. "
                        "If an immediate response is warranted right now, emit ONE safe action (`say \"...\"` for a timely reply, "
                        "or a reversible prep action like `open_app`, `open_url`, `scroll`, `click`). "
                        "Emit `noop` if still incomplete, nothing needs action yet, or the intent is destructive/irreversible."
                    )
                elif step == 1 and proactive_watch:
                    attach_frame = initial_frame
                    pin_turn = False
                    active_watch_block = (
                        "Active pending watches/tasks (keep monitoring these; do NOT repeat already-resolved alerts):\n"
                        + "\n".join(f"- {item}" for item in self._active_watch_items)
                        + "\n"
                        if self._active_watch_items
                        else ""
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: proactive_screen_change (changed_area={change_ratio * 100:.1f}%)\n"
                        f"{_res_note(attach_frame)}"
                        f"{active_watch_block}"
                        "The screen visually changed while you are observing live. Compare this new screenshot against the previous screenshot(s) in the conversation.\n"
                        "If the user asked you to monitor, watch, or report/narrate screen changes (or if an active interaction/condition calls for a response), immediately report what changed via `say \"...\"` (plus `done`) or take ONE action; output `noop` ONLY when no watch/narration is active and no proactive assistance is needed."
                    )
                elif step == 1 and not self._initial_frame_recorded:
                    attach_frame = initial_frame
                    pin_turn = True
                    self._initial_frame_recorded = True
                    frame_info = (
                        f"Initial screenshot seq={attach_frame.seq} captured at {attach_frame.ts_str} "
                        f"(archived in {self.history.history_path})."
                        if attach_frame is not None
                        else f"History archived in {self.history.history_path}."
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"User request ({source}): {goal}\n"
                        f"{frame_info}\n"
                        f"{_res_note(attach_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        + _FAST_OUTPUT
                    )
                elif step == 1:
                    attach_frame = initial_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"New user request ({source}): {goal}\n"
                        f"{_res_note(attach_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        + _FAST_OUTPUT
                    )
                elif not from_reflect:
                    # Fast closed-loop continuation: feed the freshly captured post-action screenshot
                    # AND any chronological motion frames + live audio updates that arrived AFTER it!
                    live_frames = self._drain_live_frames(
                        label=f"live_step_{step}",
                        min_ts=pending_fast_frame.ts if pending_fast_frame is not None else None,
                    )
                    if pending_fast_frame is not None:
                        live_frames = [fr for fr in live_frames if fr.seq != pending_fast_frame.seq]
                        live_frames.append(pending_fast_frame)
                        live_frames.sort(key=lambda fr: (fr.ts, fr.seq))
                    pending_fast_frame = None
                    motion_note = ""
                    if len(live_frames) >= 2:
                        had_live_motion = True
                        attach_frame, attach_extra_frames = self._sample_motion_frames(live_frames, max_frames=5)
                        shown_frames = ([attach_frame] if attach_frame else []) + attach_extra_frames
                        seq_desc = " -> ".join(f"seq={f.seq}@{f.ts_str}" for f in shown_frames)
                        motion_note = (
                            f"Motion sequence attached ({len(shown_frames)} chronological frames: {seq_desc}; "
                            "the last attached image is the current live screen).\n"
                        )
                    elif len(live_frames) == 1:
                        attach_frame = live_frames[0]
                    else:
                        attach_frame = None
                    roi_note = ""
                    if (
                        not had_live_motion
                        and attach_frame is not None
                        and pending_roi_frame is not None
                        and pending_roi_box is not None
                    ):
                        attach_extra_frames.append(pending_roi_frame)
                        rx0, ry0, rx1, ry1 = pending_roi_box
                        roi_note = (
                            f"Zoomed 1:1 ROI crop attached (second image, covering main screenshot rect "
                            f"X={rx0}..{rx1}, Y={ry0}..{ry1} around the last action point; "
                            f"emit all coordinates in the main {attach_frame.width}x{attach_frame.height} space).\n"
                        )
                    pending_roi_frame = None
                    pending_roi_box = None
                    stream_notes = ""
                    if self._live_stream_notes:
                        stream_notes = "Live stream updates:\n- " + "\n- ".join(self._live_stream_notes) + "\n"
                        self._live_stream_notes.clear()
                    self._live_speech_event.clear()
                    plan_line = f"Active plan from planner: {active_plan}\n" if active_plan else ""
                    res_frame = attach_frame if (not had_live_motion and attach_frame is not None) else (attach_extra_frames[-1] if attach_extra_frames else attach_frame)
                    if res_frame is not None and last_clean_frame is None:
                        step_pre_frame = res_frame
                    res_note_txt = _res_note(res_frame)
                    tier_cfg = str(getattr(self.cfg.agent, "perception_tier", "always_vision") or "always_vision").strip().lower()
                    tree_banner = ""
                    if (
                        tier_cfg == "auto"
                        and not force_vision_next
                        and not had_live_motion
                        and not post_action_stale_note
                        and not self._goal_needs_vision(goal)
                        and attach_frame is not None
                    ):
                        uia_n, ocr_n = self._count_ui_anchors(res_note_txt)
                        if uia_n >= 6 or (uia_n + ocr_n) >= 10:
                            tree_only_step = True
                            attach_frame = None
                            attach_extra_frames = []
                            roi_note = ""
                            tree_banner = (
                                "[TREE-ONLY STEP] Screenshot omitted because structured UIA/OCR elements are abundant. "
                                "Act via click_element/click_text/type/press, or emit `look` to request a fresh screenshot.\n"
                            )
                            self.history.log_metric(
                                "perception_tier",
                                step=step,
                                tier="tree_only",
                                uia_count=uia_n,
                                ocr_count=ocr_n,
                            )
                    force_vision_next = False
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Goal: {goal}\n"
                        f"{res_note_txt}"
                        f"{tree_banner}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task} (fast {burst_steps}/{self.cfg.agent.fast_burst_max_steps})\n"
                        f"Previous action: {pending_fast_summary}\n"
                        f"{motion_note}{roi_note}"
                        f"{post_action_stale_note}{stream_notes}"
                        f"{plan_line}"
                        "Inspect the latest screen state and stream updates. If complete, emit `done \"brief summary\"`. "
                        + _FAST_OUTPUT
                    )
                    pending_fast_summary = ""
                else:
                    # Previous reflect turn already appended the pre-think screenshot & JSON plan.
                    # If the screen kept changing in real time while planning, attach up to 3 chronological
                    # post-think frames ending with the freshest live frame!
                    from_reflect = False
                    for fresh in self._drain_live_frames(label=f"after_think_{step}"):
                        if not post_think_frames or fresh.seq != post_think_frames[-1].seq:
                            post_think_frames.append(fresh)
                    think_update_note = ""
                    if post_think_frames:
                        had_live_motion = len(post_think_frames) >= 2
                        attach_frame, attach_extra_frames = self._sample_motion_frames(post_think_frames, max_frames=5)
                        seq_span = (
                            f"seq={post_think_frames[0].seq}..{post_think_frames[-1].seq}"
                            if len(post_think_frames) > 1
                            else f"seq={post_think_frames[-1].seq}"
                        )
                        think_update_note = (
                            f"Live screen updated while planning ({len(post_think_frames)} frame(s) archived: {seq_span}). "
                            "Verify the latest live screenshot below before acting (re-ground coordinates or adapt if the scene moved).\n"
                        )
                        post_think_frames = []
                    stream_notes = ""
                    if self._live_stream_notes:
                        stream_notes = "Live stream updates during planning:\n- " + "\n- ".join(self._live_stream_notes) + "\n"
                        self._live_stream_notes.clear()
                    self._live_speech_event.clear()
                    recall_block = (
                        f"\nRecalled excerpts from {self.history.history_path}:\n{recalled_history}\n"
                        if recalled_history
                        else "\n"
                    )
                    res_frame = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Goal: {goal}\n"
                        f"{_res_note(res_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        f"{think_update_note}"
                        f"{post_action_stale_note}{stream_notes}"
                        f"Execute the planner's next_action_plan: {active_plan}"
                        f"{recall_block}"
                        + _FAST_OUTPUT
                    )
                    recalled_history = ""

                latest_attached = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                if latest_attached is not None:
                    self._last_visual_seq_seen = latest_attached.seq
                post_action_stale_note = ""
                ephemeral_probe = step == 1 and (proactive_watch or early_partial)

                def _commit_ephemeral_user() -> None:
                    if self.memory.append_user(
                        fast_user_text, frame=attach_frame, extra_frames=attach_extra_frames or None, tag=f"fast_prompt_step_{step}"
                    ):
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                llm_url_pre = getattr(getattr(self.llm, "cfg", None), "base_url", "") or ""
                is_wan_pre = bool(llm_url_pre) and not llm_url_pre.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
                if (
                    is_wan_pre
                    and not getattr(self.llm, "_dedup_enabled", False)
                    and not ephemeral_probe
                ):
                    new_img_count = (1 if attach_frame is not None else 0) + len(attach_extra_frames or [])
                    keep_prior = min(1, max(0, 2 - new_img_count))
                    if self.memory.stats()["attached_images"] > keep_prior:
                        self.memory.prune_old_images(keep_recent_frames=keep_prior)

                if ephemeral_probe:
                    action_messages = self.memory.messages_with_ephemeral_user(
                        fast_user_text, frame=attach_frame, extra_frames=attach_extra_frames or None
                    )
                else:
                    evicted_fast = self.memory.append_user(
                        fast_user_text,
                        frame=attach_frame,
                        extra_frames=attach_extra_frames or None,
                        tag="initial_fast_action" if pin_turn else f"fast_prompt_step_{step}",
                        pinned=pin_turn,
                    )
                    if evicted_fast:
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                    action_messages = self.memory.messages()

                parser = LineActionParser()
                raw_chunks: list[str] = []
                step_results: list[ActionResult] = []
                cmd_queue: asyncio.Queue[ActionCommand | None] = asyncio.Queue()

                async def executor_worker() -> None:
                    while True:
                        cmd = await cmd_queue.get()
                        if cmd is None:
                            return
                        if not self._resume_event.is_set():
                            try:
                                await asyncio.wait_for(self._resume_event.wait(), timeout=6.0)
                            except TimeoutError:
                                self._resume_event.set()
                        if self._cancel_event.is_set():
                            continue
                        if early_partial and cmd.verb.lower() not in _EARLY_PARTIAL_SAFE_VERBS:
                            res = await self.pipeline.execution.execute_command(
                                self.executor,
                                cmd,
                                self._latest_frame,
                                early_partial=True,
                                safe_partial_verbs=_EARLY_PARTIAL_SAFE_VERBS,
                            )
                            step_results.append(res)
                            continue
                        await self._emit("action.emit", step=step, raw=cmd.raw, verb=cmd.verb, args=cmd.args)
                        if cmd.verb == "look":
                            nonlocal force_vision_next
                            force_vision_next = True
                            res = ActionResult(command=cmd, ok=True, elapsed_ms=0.0)
                        elif cmd.verb == "wait":
                            # Event-driven interruptible wait:
                            # - Wakes immediately (<1ms) when live speech arrives.
                            # - For visual animations, collects a compact multi-frame motion burst rather than aborting on 1 frame.
                            t_w0 = time.perf_counter()
                            wait_ms = max(50, min(int(cmd.args.get("ms", 500)), 2500))
                            if not self._live_speech_event.is_set() and not self._cancel_event.is_set():
                                if not self._live_stream_frames and not self._live_stream_notes:
                                    self._live_stream_event.clear()
                                    try:
                                        await asyncio.wait_for(self._live_stream_event.wait(), timeout=wait_ms / 1000.0)
                                    except TimeoutError:
                                        pass
                                    # If woken by visual motion (not speech), allow up to 180ms coalesce to capture trajectory frames
                                    rem_s = (wait_ms / 1000.0) - (time.perf_counter() - t_w0)
                                    if not self._live_speech_event.is_set() and self._live_stream_frames and rem_s > 0.04:
                                        try:
                                            await asyncio.wait_for(self._live_speech_event.wait(), timeout=min(0.18, rem_s))
                                        except TimeoutError:
                                            pass
                                elif self._live_stream_frames:
                                    # Ongoing continuous animation: observe up to min(wait_ms, 550ms), waking instantly on speech
                                    try:
                                        await asyncio.wait_for(self._live_speech_event.wait(), timeout=min(wait_ms, 550) / 1000.0)
                                    except TimeoutError:
                                        pass
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                elapsed_ms=(time.perf_counter() - t_w0) * 1000.0,
                            )
                        else:
                            if not tree_only_step and cmd.verb.lower() in ("click", "double_click", "right_click"):
                                cmd = await self._maybe_second_look_refine_cmd(
                                    cmd,
                                    attach_frame or self._latest_frame,
                                    goal=goal,
                                    context_note=step_context_note,
                                )
                            t_e0 = time.perf_counter()
                            res = await self.pipeline.execution.execute_command(
                                self.executor,
                                cmd,
                                self._latest_frame,
                            )
                            if self._last_step_telemetry is not None:
                                self._last_step_telemetry.execute_ms += (time.perf_counter() - t_e0) * 1000.0
                        step_results.append(res)
                        all_executed_results.append(res)
                        await self._emit("action.result", step=step, **res.to_dict())
                        if cmd.verb == "say" and str(cmd.args.get("text", "")).strip():
                            await self._emit("assistant.reply", step=step, source="fast", text=str(cmd.args["text"]).strip())

                worker = asyncio.create_task(executor_worker())
                try:
                    if step == 1 and instant_clear:
                        raw_chunks.append(instant_clear.raw)
                        cmd_queue.put_nowait(instant_clear)
                    else:
                        async for delta in self.llm.stream_fast_action(action_messages):
                            self._last_progress_at = time.monotonic()
                            if self._cancel_event.is_set():
                                break
                            raw_chunks.append(delta)
                            for cmd in parser.feed(delta):
                                cmd_queue.put_nowait(cmd)
                        if not self._cancel_event.is_set():
                            for cmd in parser.flush():
                                cmd_queue.put_nowait(cmd)
                    cmd_queue.put_nowait(None)
                    await worker
                except BaseException:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    # Lossless interrupt commit: record already-executed lines so KV cache & action state stay intact!
                    executed_lines = [r.command.raw for r in step_results if r.command.verb != "noop"]
                    partial_reply = (
                        "\n".join(executed_lines) + "\n# interrupted by user"
                        if executed_lines
                        else "# interrupted by user before any action executed"
                    )
                    self.history.log_actions(step, partial_reply, step_results, ttft_ms=self.llm.last_ttft_ms)
                    if not ephemeral_probe or executed_lines:
                        if ephemeral_probe:
                            _commit_ephemeral_user()
                        self.memory.append_assistant(partial_reply, tag=f"fast_interrupted_step_{step}")
                    raise

                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break

                fast_usage = {} if instant_clear and step == 1 else dict(self.llm.last_usage)
                ttft_ms = 0.0 if instant_clear and step == 1 else self.llm.last_ttft_ms
                self.memory.record_usage(fast_usage)
                raw_action_text = "".join(raw_chunks).strip() or "noop"
                self.history.log_actions(step, raw_action_text, step_results, ttft_ms=ttft_ms, usage=fast_usage)
                if fast_usage or ttft_ms is not None:
                    pt = int(fast_usage.get("prompt_tokens") or 0)
                    det = fast_usage.get("prompt_tokens_details")
                    ct = int(det.get("cached_tokens") or 0) if isinstance(det, dict) else int(fast_usage.get("cache_read_input_tokens") or 0)
                    ot = int(fast_usage.get("completion_tokens") or 0)
                    self.history.log_metric(
                        "llm_fast",
                        step=step,
                        ttft_ms=round(float(ttft_ms), 1) if ttft_ms is not None else None,
                        prompt_tokens=pt,
                        cached_tokens=ct,
                        cache_hit_pct=round((ct / pt) * 100.0, 1) if pt > 0 else 0.0,
                        completion_tokens=ot,
                        attached_images=self.memory.stats()["attached_images"],
                    )

                # Early partial-speech speculative step: execute at most 1 safe prep action,
                # capture the updated post-action frame, and return immediately without slow reflection.
                if early_partial:
                    executed_safe = [
                        r for r in step_results
                        if r.command.verb.lower() in _EARLY_PARTIAL_SAFE_VERBS
                        and r.command.verb.lower() != "noop"
                        and not r.error
                    ]
                    if executed_safe:
                        _commit_ephemeral_user()
                        self.memory.append_assistant(raw_action_text, tag=f"fast_reply_step_{step}")
                        acted_any = True
                        if any(r.command.verb not in _OVERLAY_VERBS for r in executed_safe):
                            if self.cfg.agent.post_action_settle_ms > 0 and not self.cfg.agent.dry_run:
                                await asyncio.sleep(self.cfg.agent.post_action_settle_ms / 1000.0)
                            if all(r.command.verb == "wait" for r in executed_safe):
                                self._capture_if_enabled("after_early_action")
                            else:
                                await self._capture_post_action_frame(
                                    "after_early_action",
                                    fresh_after=time.time(),
                                )
                        final_status = "early_acted"
                    else:
                        final_status = "early_noop"
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                # Proactive screen watch returning `noop` keeps rolling memory 100% unpolluted (Design 3):
                # frame is still archived on disk in HistoryStore, while KV-cache prefix stays untouched!
                has_real_action = any(r.command.verb != "noop" for r in step_results)
                if proactive_watch and step == 1 and not has_real_action:
                    final_status = "noop"
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                if ephemeral_probe:
                    _commit_ephemeral_user()
                self.memory.append_assistant(raw_action_text, tag=f"fast_reply_step_{step}")

                if proactive_watch and step == 1 and has_real_action:
                    acted_any = True
                    self._state = "running"
                    self._tasks_processed += 1
                    first_summary = next((r.command.raw for r in step_results if r.command.verb != "noop"), "Proactive assist")
                    await self._emit("task.started", goal=f"[Proactive] {first_summary[:80]}", source="screen_watch")

                if any((not r.ok) or r.command.verb == "look" for r in step_results):
                    force_vision_next = True
                had_gui_action = any(
                    r.command.verb not in ("say", "done", "noop", "escalate", *_OVERLAY_VERBS) for r in step_results
                )
                had_overlay = any(r.command.verb in _OVERLAY_VERBS for r in step_results)
                any_overlay_executed_in_task |= had_overlay
                is_pure_wait = bool(step_results) and all(r.command.verb == "wait" for r in step_results)
                fast_escalated = any(r.command.verb == "escalate" for r in step_results)
                if had_gui_action:
                    any_gui_executed_in_task = True
                if had_gui_action and not is_pure_wait and self.cfg.agent.post_action_settle_ms > 0 and not self.cfg.agent.dry_run:
                    await asyncio.sleep(self.cfg.agent.post_action_settle_ms / 1000.0)

                post_frame: ScreenFrame | None = None
                post_frame_fresh = True
                if had_gui_action and not (is_pure_wait and self._live_stream_frames):
                    if is_pure_wait:
                        post_frame = self._capture_if_enabled(f"after_step_{step}")
                    else:
                        post_frame, post_frame_fresh = await self._capture_post_action_frame(
                            f"after_step_{step}",
                            fresh_after=time.time(),
                        )
                if had_gui_action and not is_pure_wait and not post_frame_fresh:
                    post_action_stale_note = (
                        "IMPORTANT: the post-action screenshot above could NOT be confirmed as fresh "
                        "(screen stream lagged behind your last action). Do NOT blindly repeat a toggle action "
                        "such as pressing space or clicking play/pause; emit `wait 600` and re-check first.\n"
                    )
                raw_post_frame = post_frame
                step_traj_recorded = False
                if (
                    raw_post_frame is not None
                    and self.cfg.agent.trajectory_collect_enabled
                    and self.cfg.agent.latent_verify_enabled
                    and self._last_real_gui_result(step_results) is not None
                ):
                    pre_clean = step_pre_frame or attach_frame or initial_frame
                    if pre_clean is not None:
                        pending_traj_tasks.append(
                            asyncio.create_task(
                                self._record_step_trajectory(
                                    goal=goal,
                                    step=step,
                                    pre_frame=pre_clean,
                                    post_frame=raw_post_frame,
                                    step_results=list(step_results),
                                )
                            )
                        )
                        step_traj_recorded = True
                if raw_post_frame is not None:
                    last_clean_frame = raw_post_frame

                marker_pt: tuple[int, int] | None = None
                if post_frame is not None and had_gui_action and not is_pure_wait:
                    post_frame, marker_pt = self._annotate_pointer_marker(
                        post_frame,
                        step_results,
                        coord_space=self.cfg.agent.coord_space,
                    )
                burst_action_results.extend(step_results)

                step_signature = "|".join(r.command.raw.strip().lower() for r in step_results)
                if is_pure_wait:
                    # Consecutive `wait` steps are normal when observing live motion; allow extended fast observation
                    # while frames are actively changing so slow reflection never interrupts mid-animation.
                    consecutive_waits += 1
                    cycle_len = 0
                    active_motion_now = had_live_motion or bool(self._live_stream_frames) or (attach_frame is not None and step > 1)
                    wait_cap = 16 if (had_live_motion or bool(self._live_stream_frames)) else 8
                    repeated_same_action = consecutive_waits >= wait_cap
                    if active_motion_now and burst_steps >= self.cfg.agent.fast_burst_max_steps - 1 and consecutive_waits < wait_cap:
                        burst_steps = max(1, self.cfg.agent.fast_burst_max_steps - 2)
                else:
                    consecutive_waits = 0
                    if had_gui_action and step_signature:
                        recent_signatures.append(step_signature)
                        if len(recent_signatures) > 8:
                            recent_signatures = recent_signatures[-8:]
                    cycle_len = _detect_cycle(recent_signatures) if had_gui_action else 0
                    repeated_same_action = cycle_len > 0
                    if repeated_same_action:
                        force_vision_next = True

                fast_emitted_done = any(r.command.verb == "done" for r in step_results)
                fast_stopped = (
                    (not step_results)
                    or fast_emitted_done
                    or fast_escalated
                    or (not had_gui_action)
                    or repeated_same_action
                    or (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps))
                    or (step >= self.cfg.agent.max_steps_per_task)
                )

                if not fast_stopped:
                    # Keep running in the ultra-fast no-CoT closed loop until Fast finishes, loops, or hits burst cap!
                    pending_fast_frame = post_frame
                    if bool(getattr(self.cfg.agent, "roi_zoom_enabled", True)) and post_frame is not None and marker_pt is not None:
                        pending_roi_frame, pending_roi_box = self._crop_pointer_roi(
                            post_frame,
                            marker_pt,
                            roi_size=int(getattr(self.cfg.agent, "roi_zoom_size", 512) or 512),
                            coord_space=self.cfg.agent.coord_space,
                        )
                    else:
                        pending_roi_frame, pending_roi_box = None, None
                    summary = "; ".join(
                        f"{r.command.raw} -> {'OK' if r.ok else f'ERR({r.error})'}" for r in step_results
                    )
                    if marker_pt is not None:
                        summary += f" (hollow red ring marks exact landing point {marker_pt[0]}, {marker_pt[1]})"
                    pending_fast_summary = summary
                    from_reflect = False
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    continue

                # Smart reflection policy:
                #   - A successful overlay-only turn is complete even in always-reflect mode.
                #   - For ANY task that executed GUI actions (or had errors/loops/empty stop), ALWAYS call
                #     the Slow Planner/Verifier once the fast loop stops so complex tasks never end prematurely!
                had_error = any(not r.ok for r in burst_action_results)
                hit_burst_cap = (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps)) and not fast_emitted_done
                empty_stop = not step_results
                fast_gave_up_noop = (not has_real_action) and (not proactive_watch)
                reflect_mode_low = self.cfg.agent.reflect_mode.lower()
                gui_needs_reflect = any_gui_executed_in_task and not (
                    reflect_mode_low == "fast_first" and fast_emitted_done and not had_error
                )
                needs_reflect = (
                    reflect_mode_low == "always"
                    or gui_needs_reflect
                    or fast_escalated
                    or fast_gave_up_noop
                    or had_error
                    or repeated_same_action
                    or hit_burst_cap
                    or empty_stop
                )

                # ScreenCaptureKit excludes our HUD, so the reflector cannot verify it visually.
                if (
                    any_overlay_executed_in_task
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                    and (fast_emitted_done or (not had_gui_action and had_overlay))
                ):
                    needs_reflect = False

                # Proactive screen-watch pure commentary/alert (`say` without GUI clicks/errors/escalate):
                # `say "..."` already streamed immediately to the user (0ms added alert latency).
                # Design 2: when the user has prior active requests in this session, run low-think System 2
                # state cleanup right after speaking to remove ONLY the fulfilled alert while preserving
                # every unfinished outer/nested watch task verbatim!
                if (
                    proactive_watch
                    and has_real_action
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                ):
                    spoken_lines = [
                        str(r.command.args.get("text", "")).strip()
                        for r in step_results
                        if r.command.verb == "say" and str(r.command.args.get("text", "")).strip()
                    ]
                    if spoken_lines and self._user_request_count > 0 and not self._cancel_event.is_set():
                        cleanup = await self.reflector.cleanup_proactive_state(
                            spoken_summary="\n".join(spoken_lines),
                            current_watches=list(self._active_watch_items),
                            memory=self.memory,
                            step=step,
                        )
                        self._active_watch_items = (
                            list(cleanup.remaining_active_watches) if cleanup.should_keep_watching else []
                        )
                        await self._emit(
                            "reflection.state_cleanup",
                            step=step,
                            resolved_items=cleanup.resolved_items,
                            remaining_active_watches=list(self._active_watch_items),
                            should_keep_watching=cleanup.should_keep_watching,
                            elapsed_ms=round(cleanup.elapsed_ms, 1),
                        )
                    needs_reflect = False

                if not needs_reflect:
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    final_status = "completed"
                    break

                # ============================================================
                # (b) POST-BURST LOW-THINK PLANNER & VERIFIER PHASE:
                #     Verifies completion quality and produces an ordered
                #     milestone plan that persists across the next fast burst!
                #     Records changed live frames in background while thinking
                #     so real-time dynamic apps/games have ZERO visual blind spots.
                # ============================================================
                if cycle_len > 0:
                    loop_note = (
                        f"Fast executor entered a {cycle_len}-step repeating loop ({' -> '.join(recent_signatures[-cycle_len:])}). "
                        "Abandon this failing sequence and choose a completely different strategy toward the main goal."
                    )
                elif consecutive_waits >= 6:
                    loop_note = (
                        f"Fast executor waited {consecutive_waits} consecutive steps without acting. "
                        "Check the latest screen state and decide whether to act now or conclude."
                    )
                elif fast_gave_up_noop:
                    loop_note = (
                        "Fast executor emitted `noop` without answering or acting on the user's direct request. "
                        "Do not leave a user request unanswered: set task_completed=false, should_continue=true, and instruct the fast executor to reply via `say \"...\"` + `done` or perform the requested action."
                    )
                else:
                    loop_note = ""

                if post_frame is None and self._live_stream_frames:
                    drained_pre_reflect = self._drain_live_frames(label=f"pre_reflect_{step}")
                    if drained_pre_reflect:
                        post_frame = drained_pre_reflect[-1]

                pre_for_verify = attach_frame or initial_frame
                if self.cfg.agent.latent_verify_enabled and pre_for_verify is not None and post_frame is not None:
                    focus_xy = self._extract_last_focus_norm(burst_action_results, post_frame)
                    latent_delta, z_pre, z_post = await asyncio.to_thread(
                        self.latent_verifier.compare_frames_with_embeddings,
                        pre_for_verify.jpeg_bytes,
                        post_frame.jpeg_bytes,
                        focus_norm_xy=focus_xy,
                    )
                    if (
                        not step_traj_recorded
                        and self.cfg.agent.trajectory_collect_enabled
                        and z_pre is not None
                        and z_post is not None
                        and burst_action_results
                    ):
                        gui_act = self._last_real_gui_result(burst_action_results)
                        if gui_act is not None:
                            patch_pair = getattr(self.latent_verifier, "last_focus_patch_pair", None)
                            await asyncio.to_thread(
                                self.trajectory_store.record_transition,
                                goal=goal,
                                step=step,
                                action_raw=gui_act.command.raw,
                                ok=gui_act.ok,
                                pre_vec=z_pre,
                                post_vec=z_post,
                                effective_distance=latent_delta.effective_distance,
                                backend=latent_delta.backend,
                                pre_patch_vec=patch_pair[0] if patch_pair else None,
                                post_patch_vec=patch_pair[1] if patch_pair else None,
                            )
                    if (
                        self.cfg.agent.latent_verify_skip_reflector
                        and not self.pipeline.verification.should_invoke_reflector(
                            pre_for_verify,
                            post_frame,
                            burst_action_results,
                            loop_note=loop_note,
                            stale_note=post_action_stale_note,
                        )
                    ):
                        if self._last_step_telemetry is not None:
                            self._last_step_telemetry.verify_skipped = True
                        await self._emit(
                            "verification.skipped",
                            step=step,
                            effective_distance=latent_delta.effective_distance,
                            backend=latent_delta.backend,
                        )
                        burst_action_results = []
                        burst_steps = 0
                        continue

                think_captured_frames: list[ScreenFrame] = []
                think_stop = asyncio.Event()

                async def _record_frames_during_think() -> None:
                    interval_s = max(0.18, self.cfg.agent.think_frame_interval_ms / 1000.0)
                    last_raw_bytes: bytes | None = self._latest_frame.jpeg_bytes if self._latest_frame is not None else None
                    while not think_stop.is_set() and not self._cancel_event.is_set():
                        if not self._live_stream_frames:
                            self._live_stream_event.clear()
                            try:
                                await asyncio.wait_for(self._live_stream_event.wait(), timeout=interval_s)
                            except TimeoutError:
                                pass
                        if think_stop.is_set() or self._cancel_event.is_set():
                            break
                        candidates: list[ScreenFrame] = []
                        if self._live_stream_frames:
                            candidates.extend(self._live_stream_frames)
                            self._live_stream_frames.clear()
                        elif self._frame_provider is not None:
                            try:
                                cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                                if cand is not None:
                                    candidates.append(cand)
                            except Exception:
                                pass
                        for cand in candidates:
                            if cand.jpeg_bytes == last_raw_bytes:
                                continue
                            ratio = await asyncio.to_thread(self._visual_diff_ratio, last_raw_bytes, cand.jpeg_bytes)
                            if ratio < 0.015:
                                continue
                            last_raw_bytes = cand.jpeg_bytes
                            prev_seq = self._frame_seq
                            saved = self._ingest_live_frame(cand, label="during_think")
                            if saved.seq != prev_seq:
                                think_captured_frames.append(saved)

                think_recorder = asyncio.create_task(_record_frames_during_think())
                try:
                    await self._emit("reflection.started", step=step)
                    t_v0 = time.perf_counter()
                    report = await self.pipeline.verification.evaluate(
                        goal=goal,
                        step=step,
                        action_results=burst_action_results,
                        memory=self.memory,
                        post_action_frame=post_frame,
                        history_path=str(self.history.history_path),
                        loop_note=loop_note,
                        frame_warning=post_action_stale_note,
                        history_bounds=self.history.time_bounds(),
                        session_index=self.history.session_index(),
                    )
                    if self._last_step_telemetry is not None:
                        self._last_step_telemetry.verify_ms += (time.perf_counter() - t_v0) * 1000.0
                    burst_action_results = []
                    burst_steps = 0
                    recent_signatures.clear()
                    consecutive_waits = 0
                    from_reflect = True
                    if report.evicted_before_call:
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                    decision = report.decision
                    self._last_reflection = decision
                    self.history.log_reflection(
                        step,
                        decision,
                        elapsed_ms=report.elapsed_ms,
                        reasoning_preview=report.reasoning_content,
                    )

                    # Slow-model tool loop: supports BOTH interval history recall (actions + screenshots)
                    # AND controlled local bash execution (`run_bash ...`), strictly Append-Only for 100% KV hit.
                    tool_rounds = 0
                    max_tool_rounds = max(1, int(self.cfg.agent.slow_max_tool_rounds))
                    while decision.should_continue and tool_rounds < max_tool_rounds:
                        recall_req = parse_recall_directive(decision.next_action_plan)
                        bash_cmd = (
                            parse_bash_directive(decision.next_action_plan)
                            if (recall_req is None and self.cfg.agent.allow_slow_bash)
                            else None
                        )
                        if recall_req is None and bash_cmd is None:
                            break
                        tool_rounds += 1
                        if recall_req is not None:
                            await self._emit("history.recalling", step=step, request=decision.next_action_plan[:80])
                            recalled = self.history.recall_window(
                                recall_req["start"],
                                recall_req["end"],
                                last_seconds=recall_req["last_seconds"],
                                keyword=recall_req["keyword"],
                                range_kind=recall_req.get("range_kind"),
                                range_start=recall_req.get("range_start"),
                                range_end=recall_req.get("range_end"),
                            )
                            self.history.log_recall(recalled)
                            await self._emit(
                                "history.recalled",
                                step=step,
                                range=recalled.range_desc or f"{recalled.start_ts_str}..{recalled.end_ts_str}",
                                keyword=recalled.keyword,
                                matched_lines=recalled.total_matched_lines,
                                attached_frames=len(recalled.frames),
                            )
                            report = await self.pipeline.verification.evaluate_with_recall(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                recalled=recalled,
                                history_path=str(self.history.history_path),
                                recall_index=tool_rounds,
                            )
                        else:
                            assert bash_cmd is not None
                            await self._emit("bash.started", step=step, command=bash_cmd)
                            bash_res = await run_safe_bash(
                                bash_cmd,
                                cwd=self.history.session_dir,
                                timeout_s=self.cfg.agent.slow_bash_timeout_s,
                                allowlist=(
                                    self.cfg.agent.slow_bash_allowlist
                                    if self.cfg.agent.slow_bash_allowlist_enabled
                                    else None
                                ),
                            )
                            self.history.log_bash(
                                bash_res.command,
                                exit_code=bash_res.exit_code,
                                elapsed_ms=bash_res.elapsed_ms,
                                stdout=bash_res.stdout,
                                stderr=bash_res.stderr,
                                blocked=bash_res.blocked,
                            )
                            await self._emit(
                                "bash.result",
                                step=step,
                                command=bash_res.command,
                                exit_code=bash_res.exit_code,
                                blocked=bash_res.blocked,
                                timed_out=bash_res.timed_out,
                                elapsed_ms=round(bash_res.elapsed_ms, 1),
                            )
                            report = await self.pipeline.verification.evaluate_with_bash(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                bash_result=bash_res,
                                tool_index=tool_rounds,
                            )
                        if report.evicted_before_call:
                            st = self.memory.stats()
                            self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                        decision = report.decision
                        self._last_reflection = decision
                        self.history.log_reflection(
                            step,
                            decision,
                            elapsed_ms=report.elapsed_ms,
                            reasoning_preview=report.reasoning_content,
                        )
                finally:
                    think_stop.set()
                    think_recorder.cancel()
                    await asyncio.gather(think_recorder, return_exceptions=True)

                # Grab any final post-think frames if the screen actually changed meaningfully while thinking
                if self._live_stream_frames:
                    for saved_end in self._drain_live_frames(label="during_think"):
                        if not think_captured_frames or saved_end.seq != think_captured_frames[-1].seq:
                            think_captured_frames.append(saved_end)
                elif self._frame_provider is not None and not decision.task_completed and decision.should_continue:
                    try:
                        end_cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                    except Exception:
                        end_cand = None
                    if end_cand is not None:
                        prev_b = (think_captured_frames[-1] if think_captured_frames else self._latest_frame)
                        ratio = await asyncio.to_thread(
                            self._visual_diff_ratio,
                            prev_b.jpeg_bytes if prev_b is not None else None,
                            end_cand.jpeg_bytes,
                        )
                        if ratio >= 0.015:
                            prev_seq = self._frame_seq
                            saved_end = self._ingest_live_frame(end_cand, label="during_think")
                            if saved_end.seq != prev_seq:
                                think_captured_frames.append(saved_end)
                post_think_frames = think_captured_frames

                ctx_stats = self.memory.stats()
                await self._emit(
                    "reflection.json",
                    step=step,
                    decision=decision.model_dump(),
                    elapsed_ms=round(report.elapsed_ms, 1),
                    usage=report.usage,
                    has_reasoning=bool(report.reasoning_content),
                )
                await self._emit("context.stats", **ctx_stats)

                all_steps.append({
                    "step": step,
                    "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                    "fast_usage": fast_usage,
                    "actions": [r.to_dict() for r in step_results],
                    "reflection": decision.model_dump(),
                    "reflection_elapsed_ms": round(report.elapsed_ms, 1),
                    "reflection_usage": report.usage,
                })

                plan_txt = (decision.next_action_plan or "").strip()
                terminal_say_cmd: ActionCommand | None = None
                if plan_txt:
                    # Match `say "..."` optionally followed by `and done` / `then done` / `| done` / newline `done`
                    m_say = re.match(
                        r'^\s*say\s+"((?:[^"\\]|\\.)*)"\s*(?:(?:and|then|&|;|\||\n)\s*done(?:\b.*)?)?$',
                        plan_txt,
                        flags=re.IGNORECASE | re.DOTALL,
                    )
                    if m_say:
                        terminal_say_cmd = parse_action_line(f'say "{m_say.group(1)}"')
                    elif decision.task_completed:
                        cand = parse_action_line(plan_txt.splitlines()[0])
                        if cand is not None and cand.verb == "say" and cand.args.get("text"):
                            terminal_say_cmd = cand

                if decision.task_completed or (terminal_say_cmd is not None and decision.should_continue):
                    # Deliver terminal `say "..."` directly from the reflection output without wasting
                    # an extra 1.4s FAST LLM round-trip just to echo the same reply!
                    if terminal_say_cmd is not None and terminal_say_cmd.args.get("text"):
                        say_text = str(terminal_say_cmd.args["text"])
                        await self._emit("assistant.reply", step=step, text=say_text)
                        await self._emit("action.emit", step=step, raw=terminal_say_cmd.raw, verb=terminal_say_cmd.verb, args=terminal_say_cmd.args)
                        say_res = await self.executor.execute(terminal_say_cmd, post_frame or initial_frame)
                        await self._emit("action.result", step=step, **say_res.to_dict())
                        self.history.log_actions(step, terminal_say_cmd.raw, [say_res])
                    final_status = "completed"
                    break
                if not decision.should_continue:
                    final_status = "paused"
                    break
                active_plan = decision.next_action_plan

            # Always keep inline WAN images capped at <=1 after task completion/interruption so the next
            # turn appends 1 fresh frame (<=2 total) without invalidating the KV-cache prefix via pruning.
            llm_url = getattr(getattr(self.llm, "cfg", None), "base_url", "") or ""
            is_public_wan = bool(llm_url) and not llm_url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
            if (
                is_public_wan
                and not getattr(self.llm, "_dedup_enabled", False)
                and not early_partial
                and not proactive_watch
                and self.memory.stats()["attached_images"] > 1
            ):
                self.memory.prune_old_images(keep_recent_frames=1)
            # Once model output stops cleanly, proactively rollover if >= idle watermark & warm-prefill KV cache!
            if final_status != "stopped":
                if self.memory.should_idle_rollover():
                    if self.memory.rollover_for_prefill():
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                self._schedule_background_prefill()

            if (
                final_status == "completed"
                and self.cfg.agent.macro_replay_enabled
                and not proactive_watch
                and not early_partial
                and all_executed_results
            ):
                rec_size = (
                    (int(self._latest_frame.width), int(self._latest_frame.height))
                    if self._latest_frame is not None
                    else None
                )
                rec_fg = ""
                if hasattr(self.executor, "foreground_window_title"):
                    try:
                        rec_fg = str(self.executor.foreground_window_title() or "")  # type: ignore[attr-defined]
                    except Exception:
                        rec_fg = ""
                self.macro_store.record_success(
                    goal,
                    all_executed_results,
                    verified=True,
                    app_identity=rec_fg,
                    frame_size=rec_size,
                )

            result = {
                "status": final_status,
                "goal": goal,
                "total_steps": step,
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
                "context": self.memory.stats(),
            }
            if pending_traj_tasks and not self._cancel_event.is_set():
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*pending_traj_tasks, return_exceptions=True),
                        timeout=1.5,
                    )
                except (TimeoutError, asyncio.CancelledError):
                    for tt in pending_traj_tasks:
                        if not tt.done():
                            tt.cancel()
                pending_traj_tasks.clear()
            if acted_any:
                await self._emit("task.completed", status=final_status, goal=goal, total_steps=step)
            return result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}" if str(exc).strip() else type(exc).__name__
            await self._emit("error", message=err_msg, goal=goal, step=step)
            if acted_any:
                await self._emit("task.completed", status="error", goal=goal, total_steps=step)
            return {
                "status": "error",
                "goal": goal,
                "total_steps": step,
                "error": err_msg,
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "context": self.memory.stats(),
            }
        finally:
            if pending_traj_tasks:
                if self._cancel_event.is_set():
                    for t in pending_traj_tasks:
                        if not t.done():
                            t.cancel()
                else:
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(*pending_traj_tasks, return_exceptions=True),
                            timeout=2.0,
                        )
                    except (TimeoutError, asyncio.CancelledError):
                        for t in pending_traj_tasks:
                            if not t.done():
                                t.cancel()
            if acted_any:
                self.last_action_finished_at = time.monotonic()
            self._state = "idle"
            self._current_goal = None
            self.scheduler.mark_foreground_active(False)
            fin_env = self._active_task_envelope
            if fin_env is not None and not early_partial and not proactive_watch:
                self.scheduler.trace.record(
                    trace_id=fin_env.trace_id,
                    session_id=self.session_id,
                    task_id=fin_env.task_id,
                    revision=fin_env.revision,
                    priority=PriorityClass.P3_ACTIVE_EXEC,
                    stage="task_finished",
                    stage_start_ms=time.monotonic() * 1000.0,
                    task_start_ms=fin_env.created_monotonic_ms,
                    cancel_reason="cancelled" if final_status == "stopped" else "",
                    failure_reason="" if final_status in ("completed", "stopped", "early_acted", "early_noop") else final_status,
                    metadata={"final_status": final_status},
                )
            queued = self._pending_partial_text
            if early_partial and queued and not self._cancel_event.is_set():
                self._pending_partial_text = None
                self._partial_requeue_task = asyncio.create_task(self.submit_partial_speech(queued, wait=False))
            elif (
                final_status != "stopped"
                and not early_partial
                and not proactive_watch
                and not self._cancel_event.is_set()
                and self._command_queue
            ):
                next_goal, next_source = self._command_queue.popleft()
                self._queue_drain_task = asyncio.create_task(
                    self.submit_text(next_goal, source=next_source, wait=False)
                )

    async def aclose(self) -> None:
        self._command_queue.clear()
        if self._queue_drain_task is not None and not self._queue_drain_task.done():
            self._queue_drain_task.cancel()
            await asyncio.gather(self._queue_drain_task, return_exceptions=True)
            self._queue_drain_task = None
        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        await self.stop_current(reason="shutdown")
        self.latent_verifier.unload()
        self.latent_predictor.unload()
        if self._owns_llm:
            if hasattr(self.llm, "aclose"):
                await self.llm.aclose()
        elif hasattr(self.llm, "release_remote_session"):
            await self.llm.release_remote_session()  # type: ignore[attr-defined]
        if self._owns_asr and hasattr(self.asr, "aclose"):
            await self.asr.aclose()  # type: ignore[attr-defined]
