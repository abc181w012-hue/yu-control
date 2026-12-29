"""MiniSkydive Protocol v1 WebSocket bridge (`/v1/session`) for MiniSkydive.app.

Connects the native macOS Swift App shell (ScreenCaptureKit + MicStreamer + native
Quartz/AX Executor + floating Buddy/HUD overlay) directly to `SkyDiveRuntime`:
  - Incoming 24 kHz PCM16 audio -> local Silero ONNX VAD -> OpenAI-compatible Qwen3-ASR-1.7B HTTP
  - Incoming JPEG screen frames -> live memory + timestamped `history.txt` / `frames/`
  - Outgoing fast no-CoT actions -> translated from 0..1000 grid to frame pixels and
    dispatched immediately line-by-line via `computer.commands` to the macOS App
  - Post-action low-thinking JSON reflection -> shared 32K KV-cache multi-turn history
"""
from __future__ import annotations

import asyncio
from collections import deque
import copy
import json
import math
import sys
import time
import uuid
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image
from starlette.websockets import WebSocket, WebSocketDisconnect

from ..actions.esc_monitor import GlobalEscMonitor
from ..actions.executor import (
    capture_macos_screen,
    capture_platform_screen,
    normalize_device_target,
)
from ..actions.parser import match_instant_clear, match_instant_partial_prep
from ..agent.audio_pipeline import common_stable_prefix, is_revoke_partial
from ..agent.runtime import SkyDiveRuntime, _OVERLAY_VERBS
from ..audio.asr import _looks_like_english_text
from ..audio.echo_filter import SelfAudioGate
from ..context.history_store import HistoryStore
from ..llm.realtime_bridge import RealtimeSessionBridge, resolve_realtime_provider
from ..types import EngineEvent, ScreenFrame
from .session_wire import (
    MEDIA_HEADER,
    MODES,
    _SkydiveWireExecutor,
    _build_ink_stroke,
    _foreground_window_title,
    _frame_size,
    _ink_payload,
    _is_incomplete_partial_prefix,
    _is_privacy_sensitive_title,
    _is_voice_filler,
    _pixel,
    _redact_action_for_log,
    resample_pcm16,
    translate_command_to_skydive,
)


class SkydiveAppSession:
    """One connected `Skydive-Agent.app` WebSocket session backed by `SkyDiveRuntime`."""

    def __init__(self, ws: WebSocket, base_runtime: SkyDiveRuntime) -> None:
        self.ws = ws
        self.base_runtime = base_runtime
        self.session_id = "s_" + uuid.uuid4().hex[:16]
        self._t0 = time.monotonic()
        self._send_lock = asyncio.Lock()

        self.mode: str = "dry-run"
        self.modes: set[str] = {"dry-run"}
        self.drive_consent: bool = False
        self.display_id: int = 0
        self.target_app: str | None = None
        self.status_label: str = "Listening"
        self.status_detail: str | None = None
        self.client_state: dict[str, Any] = {}

        self.live_on: bool = True
        self._ptt_audio = bytearray()
        self._audio_logged_nonzero: bool = False
        self._echo_gate = SelfAudioGate(
            sample_rate=24000,
            ring_ms=600,
            corr_threshold=float(getattr(base_runtime.cfg.vad, "echo_corr_threshold", 0.55) or 0.55),
        )
        self._echo_suppressed_count: int = 0
        self._last_echo_metric_at: float = 0.0
        self._asr_tasks: set[asyncio.Task[Any]] = set()
        self._asr_in_flight: int = 0
        self._utterance_gen: int = 0
        self._partial_asr_task: asyncio.Task[Any] | None = None
        self._spec_asr_task: asyncio.Task[Any] | None = None
        self._spec_asr_gen: int = -1
        self._last_partial_text: str = ""
        self._prev_partial_raw: str = ""
        self._last_dispatched_stable_prefix: str = ""
        self._early_acted_count: int = 0
        self._early_attempt_count: int = 0
        self._last_early_partial_len: int = 0
        self._utterance_speech_start_at: float = 0.0
        self._utterance_first_action_at: float | None = None
        self._utterance_speech_end_at: float | None = None
        self._last_watch_at: float = 0.0
        self._consecutive_watch_noops: int = 0
        self._last_bg_archive_at: float = 0.0
        self._last_live_frame_push_at: float = 0.0
        self._watch_paused_by_escape: bool = False
        self._cmd_serial: int = 0
        self._pending: dict[str, asyncio.Future[Any]] = {}

        self.latest_app_frame: ScreenFrame | None = None
        self.latest_app_seq: int = 0
        self._last_app_frame_at: float = 0.0
        self.client_capabilities: set[str] = set()
        self._app_frames_by_seq: dict[int, ScreenFrame] = {}
        self._fresh_frame_futures: dict[str, asyncio.Future[ScreenFrame | None]] = {}
        self._local_watch_seq: int = 0
        self._local_watch_prev_gray: np.ndarray | None = None
        self._local_watch_task: asyncio.Task[Any] | None = None
        self._frame_ready = asyncio.Event()

        self._task_serial: int = 0
        self._active_task_id: str | None = None
        self._tasks: dict[str, dict[str, Any]] = {}
        self._pending_asr_elapsed_ms: float | None = None
        self._recent_voice_lines: deque[tuple[float, str, str]] = deque(maxlen=8)
        self._step_fast_said: bool = False
        self._has_emitted_ink: bool = False
        self._utterance_emitted_ink: bool = False
        self._esc_monitor: GlobalEscMonitor | None = None
        self._realtime: RealtimeSessionBridge | None = None

        # Build a session-scoped SkyDiveRuntime with isolated KV memory, history, VAD,
        # and per-session LLM headers/image-dedup tracking (reusing the HTTP pool + ASR client).
        cfg = copy.deepcopy(base_runtime.cfg)
        cfg.agent.auto_capture_screen = False
        self._wire_executor = _SkydiveWireExecutor(self)
        session_llm = (
            base_runtime.llm.for_session(self.session_id)
            if hasattr(base_runtime.llm, "for_session")
            else base_runtime.llm
        )
        memory_id = (
            cfg.context.desktop_memory_id
            if cfg.context.persistent_desktop_memory
            else self.session_id
        )
        self.runtime = SkyDiveRuntime(
            cfg,
            llm=session_llm,
            asr=base_runtime.asr,
            executor=self._wire_executor,
            history=HistoryStore(
                cfg.context.runs_dir,
                session_id=memory_id,
                include_legacy_sessions=cfg.context.persistent_desktop_memory,
            ),
            frame_provider=self._provide_latest_frame,
            fresh_frame_provider=self._capture_fresh_frame,
        )
        self.runtime.pipeline.perception.extra_context_provider = self._provide_ocr_context
        self.runtime.on_event(self._on_runtime_event)

    def _provide_ocr_context(self, _frame: ScreenFrame) -> str:
        parts: list[str] = []
        uia_raw = self.client_state.get("uia_markers")
        if isinstance(uia_raw, str) and uia_raw.strip():
            parts.append(uia_raw.strip()[:2400])
        ocr_raw = self.client_state.get("ocr_markers")
        if isinstance(ocr_raw, str) and ocr_raw.strip():
            parts.append(ocr_raw.strip()[:2400])
        return "\n".join(parts)

    def _now(self) -> float:
        return round(time.monotonic() - self._t0, 6)

    def next_cmd_id(self) -> str:
        self._cmd_serial += 1
        return f"c_{self._cmd_serial:012d}"

    def _realtime_active(self) -> bool:
        return resolve_realtime_provider(self.runtime.cfg.llm) is not None

    async def notify_config_updated(self) -> None:
        if self._realtime is not None:
            await self._realtime.on_config_updated()

    def _ensure_realtime_bridge(self) -> RealtimeSessionBridge:
        if self._realtime is None:
            async def _open_rt_task(title: str) -> None:
                await self._close_active_tasks("stopped", outcome="superseded", reason="superseded_by_new_input")
                self._task_serial += 1
                tid = str(self._task_serial)
                self._active_task_id = tid
                rec = {"task_id": tid, "title": title[:140], "state": "active", "notes": []}
                self._tasks[tid] = rec
                await self.emit("task.updated", **rec)

            async def _close_rt_task(outcome: str, reason: str) -> None:
                await self._close_active_tasks(
                    "done" if outcome == "completed" else "stopped",
                    outcome=outcome,
                    reason=reason,
                )

            self._realtime = RealtimeSessionBridge(
                cfg_getter=lambda: self.runtime.cfg.llm,
                coord_space_getter=lambda: self.runtime.cfg.agent.coord_space,
                max_steps_getter=lambda: self.runtime.cfg.agent.max_steps_per_task,
                latest_frame_getter=lambda: self.latest_app_frame or self._provide_latest_frame(self.latest_app_seq),
                fresh_frame_capturer=self._capture_fresh_frame,
                action_executor=self._wire_executor.execute,
                event_emitter=self.emit,
                label_setter=self.set_label,
                on_task_open=_open_rt_task,
                on_task_close=_close_rt_task,
                pcm24_to_16k=lambda pcm: resample_pcm16(pcm, 24000, 16000),
            )
        return self._realtime

    def _resolved_target(self) -> str:
        return normalize_device_target(self.runtime.cfg.agent.device_target, platform_override=sys.platform)

    def _capture_local_target(self, *, max_edge: int, jpeg_quality: int, seq: int) -> ScreenFrame:
        target = self._resolved_target()
        if target == "macos":
            return capture_macos_screen(max_edge=max_edge, jpeg_quality=jpeg_quality, seq=seq)
        cfg_a = self.runtime.cfg.agent
        return capture_platform_screen(
            target=target,
            max_edge=max_edge,
            jpeg_quality=jpeg_quality,
            seq=seq,
            adb_serial=cfg_a.adb_serial,
            adb_path=cfg_a.adb_path,
        )

    def _provide_latest_frame(self, seq: int) -> ScreenFrame:
        max_edge = max(640, self.runtime.cfg.agent.watch_max_edge)
        quality = getattr(self.runtime.cfg.agent, "jpeg_quality", 48)
        target = self._resolved_target()
        if target != "android" and self.latest_app_frame is not None:
            f = self.latest_app_frame
            f = SkyDiveRuntime._downscale_frame(f, max_edge, jpeg_quality=quality)
            return ScreenFrame(
                jpeg_bytes=f.jpeg_bytes,
                width=f.width,
                height=f.height,
                seq=seq,
                ts=f.ts,
                mime_type=f.mime_type,
                bounds=f.bounds,
            )
        can_local = (
            (target == "android")
            or (target == "macos" and sys.platform == "darwin")
            or (target == "windows" and sys.platform == "win32")
            or (target == "linux" and sys.platform.startswith("linux"))
        )
        if can_local and not self.runtime.cfg.agent.dry_run:
            try:
                return self._capture_local_target(
                    max_edge=max_edge,
                    jpeg_quality=quality,
                    seq=seq,
                )
            except Exception as exc:
                print(f"[SCREEN] Local {target} capture fallback failed: {exc}", flush=True)
        # Fallback synthetic empty frame only if neither App nor local device capture succeeded
        im = Image.new("RGB", (896, 560), (24, 28, 36))
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=60)
        return ScreenFrame(jpeg_bytes=buf.getvalue(), width=896, height=560, seq=seq)

    async def _capture_fresh_frame(self, seq: int) -> ScreenFrame | None:
        """Request a pull-based fresh screenshot from the App or connected Android phone."""
        if self.runtime.cfg.agent.dry_run:
            return None
        t_cf0 = time.perf_counter()
        if self._resolved_target() == "android":
            max_edge = max(640, self.runtime.cfg.agent.watch_max_edge)
            quality = getattr(self.runtime.cfg.agent, "jpeg_quality", 55)
            try:
                res_android = await asyncio.to_thread(
                    self._capture_local_target,
                    max_edge=max_edge,
                    jpeg_quality=quality,
                    seq=seq,
                )
                confirm_ms = round((time.perf_counter() - t_cf0) * 1000.0, 1)
                await self.emit(
                    "frame.confirmed",
                    request_id="adb_pull",
                    seq=res_android.seq,
                    ok=True,
                    confirm_frame_ms=confirm_ms,
                )
                return res_android
            except Exception as exc:
                print(f"[SCREEN] Android fresh post-action capture failed: {exc}", flush=True)
                await self.emit(
                    "frame.confirmed",
                    request_id="adb_pull",
                    seq=seq,
                    ok=False,
                    confirm_frame_ms=round((time.perf_counter() - t_cf0) * 1000.0, 1),
                )
                return None
        if "fresh_frame" not in self.client_capabilities:
            return None
        loop = asyncio.get_running_loop()
        req_id = "fr_" + uuid.uuid4().hex[:16]
        fut: asyncio.Future[ScreenFrame | None] = loop.create_future()
        self._fresh_frame_futures[req_id] = fut
        try:
            await self.emit("media.frame.request", request_id=req_id)
            fresh = await asyncio.wait_for(fut, timeout=0.9)
            await self.emit(
                "frame.confirmed",
                request_id=req_id,
                seq=fresh.seq if fresh is not None else seq,
                ok=fresh is not None,
                confirm_frame_ms=round((time.perf_counter() - t_cf0) * 1000.0, 1),
            )
            return fresh
        except TimeoutError:
            print("[SCREEN] On-demand fresh frame request timed out; falling back", flush=True)
            await self.emit(
                "frame.confirmed",
                request_id=req_id,
                seq=seq,
                ok=False,
                confirm_frame_ms=round((time.perf_counter() - t_cf0) * 1000.0, 1),
            )
            return None
        except Exception as exc:
            print(f"[SCREEN] On-demand fresh frame request failed: {exc}", flush=True)
            return None
        finally:
            self._fresh_frame_futures.pop(req_id, None)

    async def emit(self, kind: str, **data: Any) -> None:
        if kind == "say":
            said_text = str(data.get("text") or "").strip()
            if said_text:
                self._recent_voice_lines.append((time.monotonic(), "助手", said_text[:160]))
        if kind == "ink.draw":
            is_draw = data.get("shape") != "clear"
            self._has_emitted_ink = is_draw
            if is_draw:
                self._utterance_emitted_ink = True
            else:
                self._utterance_emitted_ink = False
        payload = json.dumps(
            {
                "type": kind,
                "id": "evt_" + uuid.uuid4().hex[:20],
                "session": self.session_id,
                "ts": self._now(),
                "data": data,
            },
            allow_nan=False,
        )
        async with self._send_lock:
            await self.ws.send_text(payload)

    async def set_label(self, label: str, detail: str | None = None) -> None:
        if label != self.status_label or detail != self.status_detail:
            self.status_label = label
            self.status_detail = detail
            d: dict[str, Any] = {"label": label}
            if detail:
                d["detail"] = detail
            await self.emit("computer.label.updated", **d)

    async def request_cmd(self, cmd_id: str, item: dict[str, Any], *, timeout: float = 30.0) -> dict[str, Any] | None:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[cmd_id] = fut
        try:
            await self.emit("computer.commands", cmds=[item], frame_seq=item.get("frame_seq"))
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError:
            return None
        finally:
            self._pending.pop(cmd_id, None)

    def _resolve(self, key: str, value: Any) -> None:
        fut = self._pending.get(key)
        if fut is not None and not fut.done():
            fut.set_result(value)

    def consume_asr_elapsed_ms(self) -> float | None:
        val = self._pending_asr_elapsed_ms
        self._pending_asr_elapsed_ms = None
        return round(float(val), 1) if isinstance(val, (int, float)) and val >= 0 else None

    def mark_fast_said(self) -> None:
        self._step_fast_said = True

    def append_task_note(self, note: str) -> None:
        if self._active_task_id and self._active_task_id in self._tasks:
            self._tasks[self._active_task_id]["notes"].append(note)

    async def _close_active_tasks(
        self,
        final_state: str = "stopped",
        *,
        outcome: str | None = None,
        reason: str | None = None,
    ) -> None:
        eff_outcome = outcome or ("completed" if final_state == "done" else "cancelled")
        closed_ids: list[str] = []

        async def _finalize_rec(tid: str, rec: dict[str, Any]) -> None:
            rec["state"] = final_state
            rec["outcome"] = eff_outcome
            if reason:
                rec["reason"] = reason
            await self.emit("task.updated", **rec)
            await self.emit(
                "task.outcome",
                task_id=tid,
                state=final_state,
                outcome=eff_outcome,
                reason=reason,
            )

        if self._active_task_id and self._active_task_id in self._tasks:
            rec = self._tasks[self._active_task_id]
            if rec.get("state") == "active":
                await _finalize_rec(self._active_task_id, rec)
                closed_ids.append(self._active_task_id)
        for tid, rec in list(self._tasks.items()):
            if tid not in closed_ids and rec.get("state") == "active":
                await _finalize_rec(tid, rec)
        self._active_task_id = None

    async def _on_runtime_event(self, ev: EngineEvent) -> None:
        try:
            if ev.type == "task.started":
                self._step_fast_said = False
                if ev.data.get("source") == "screen_watch" or self._active_task_id is None:
                    self._task_serial += 1
                    tid = str(self._task_serial)
                    self._active_task_id = tid
                    rec = {"task_id": tid, "title": str(ev.data.get("goal") or "Proactive assist"), "state": "active", "notes": []}
                    self._tasks[tid] = rec
                    await self.emit("task.updated", **rec)
                await self.set_label("Working", detail="Action")
            elif ev.type == "action.emit":
                verb = str(ev.data.get("verb") or "").lower()
                print(f"[FAST step={ev.data.get('step')}] {_redact_action_for_log(str(ev.data.get('raw') or ''))}", flush=True)
                if self.runtime._state == "watching":
                    if verb == "noop":
                        self._consecutive_watch_noops += 1
                    else:
                        self._consecutive_watch_noops = 0
                if verb != "noop":
                    await self.set_label("Working", detail="Action")
            elif ev.type == "action.result":
                self._log_metric(
                    "action",
                    step=ev.data.get("step"),
                    verb=str(ev.data.get("verb") or ""),
                    ok=bool(ev.data.get("ok", False)),
                    elapsed_ms=round(float(ev.data.get("elapsed_ms") or 0.0), 2),
                )
            elif ev.type == "reflection.started":
                await self.set_label("Working", detail="Planning")
            elif ev.type == "history.recalling":
                await self.set_label("Working", detail="Search")
            elif ev.type == "history.recalled":
                print(
                    f"[RECALL step={ev.data.get('step')}] range={ev.data.get('range')} "
                    f"lines={ev.data.get('matched_lines')} frames={ev.data.get('attached_frames')}",
                    flush=True,
                )
                self.append_task_note(f"Memory recall ({ev.data.get('range')}, {ev.data.get('attached_frames')} frames)")
                await self.set_label("Working", detail="Planning")
            elif ev.type == "bash.started":
                await self.set_label("Working", detail="Tool")
            elif ev.type == "bash.result":
                cmd_head = str(ev.data.get("command") or "").strip().splitlines()[0][:60]
                print(
                    f"[BASH step={ev.data.get('step')}] rc={ev.data.get('exit_code')} "
                    f"{ev.data.get('elapsed_ms')}ms cmd={cmd_head!r}",
                    flush=True,
                )
                self._log_metric(
                    "bash",
                    step=ev.data.get("step"),
                    exit_code=ev.data.get("exit_code"),
                    elapsed_ms=ev.data.get("elapsed_ms"),
                )
                self.append_task_note(f"Bash (rc={ev.data.get('exit_code')}): {cmd_head}")
                await self.set_label("Working", detail="Planning")
            elif ev.type == "reflection.json":
                dec = ev.data.get("decision") or {}
                plan = str(dec.get("next_action_plan") or "").strip()
                print(
                    f"[REFLECT step={ev.data.get('step')}] {ev.data.get('elapsed_ms')}ms "
                    f"done={dec.get('task_completed')} cont={dec.get('should_continue')} "
                    f"plan={plan[:100]!r}",
                    flush=True,
                )
                ref_usage = ev.data.get("usage") if isinstance(ev.data.get("usage"), dict) else {}
                ref_pt = int(ref_usage.get("prompt_tokens") or 0)
                ref_det = ref_usage.get("prompt_tokens_details")
                ref_ct = int(ref_det.get("cached_tokens") or 0) if isinstance(ref_det, dict) else int(ref_usage.get("cache_read_input_tokens") or 0)
                self._log_metric(
                    "reflect",
                    step=ev.data.get("step"),
                    elapsed_ms=ev.data.get("elapsed_ms"),
                    done=bool(dec.get("task_completed")),
                    cont=bool(dec.get("should_continue")),
                    prompt_tokens=ref_pt,
                    cached_tokens=ref_ct,
                    cache_hit_pct=round((ref_ct / ref_pt) * 100.0, 1) if ref_pt > 0 else 0.0,
                )
                if plan:
                    self.append_task_note(plan)
                self._step_fast_said = False
                if dec.get("should_continue") and not dec.get("task_completed"):
                    await self.set_label("Working", detail="Action")
            elif ev.type == "task.completed":
                status = str(ev.data.get("status", "completed"))
                self._log_metric("task", status=status)
                if status in ("early_acted", "early_noop"):
                    if self.runtime._state != "running" and self._asr_in_flight == 0:
                        await self.set_label("Listening" if self.live_on else "Idle")
                    return
                outcome_map = {
                    "completed": "completed",
                    "max_steps": "max_steps",
                    "paused": "paused",
                    "error": "error",
                    "stopped": "cancelled",
                }
                mapped_outcome = outcome_map.get(status, status)
                await self._close_active_tasks(
                    "done" if status == "completed" else "stopped",
                    outcome=mapped_outcome,
                    reason=status,
                )
                await self.set_label("Listening" if self.live_on else "Idle")
            elif ev.type == "task.stopped":
                stop_reason = str(ev.data.get("reason") or "user_stop")
                stop_outcome = (
                    "superseded"
                    if stop_reason in ("superseded_by_new_input", "superseded_by_partial_speech", "superseded_by_instant_partial")
                    else "cancelled"
                )
                await self._close_active_tasks("stopped", outcome=stop_outcome, reason=stop_reason)
                if stop_reason not in ("superseded_by_new_input", "superseded_by_partial_speech"):
                    await self.set_label("Listening" if self.live_on else "Paused")
            elif ev.type == "error":
                stage = str(ev.data.get("stage", "runtime"))
                msg = str(ev.data.get("message") or "Unknown error")[:200]
                print(f"[ERROR] {stage}: {msg}", flush=True)
                await self.emit("error", code=stage, message=msg)
                if ev.data.get("goal") is not None or self.runtime.is_idle:
                    await self._close_active_tasks("stopped", outcome="error", reason=f"{stage}:{msg[:80]}")
                    await self.set_label("Listening" if self.live_on else "Idle")
        except Exception:
            pass

    async def _start_task(self, text: str, *, source: str) -> None:
        goal = text.strip()
        if not goal:
            return
        self._watch_paused_by_escape = False
        self._consecutive_watch_noops = 0
        # If an early-action preparatory step from THIS utterance is nearly done, give it at most 150ms
        # so the final utterance never feels sluggish waiting on a speculative step.
        if (
            self.runtime._state == "early_acting"
            and self.runtime._active_task is not None
            and not self.runtime._active_task.done()
        ):
            try:
                await asyncio.wait_for(asyncio.shield(self.runtime._active_task), timeout=0.15)
            except (TimeoutError, BaseException):
                pass
        if source != "voice":
            self._pending_asr_elapsed_ms = None
        # Phase 2 (#5): while a task is actively running, explicit stop/revoke cancels immediately,
        # whereas normal follow-up commands queue behind the active task instead of aborting it.
        if (
            getattr(self.runtime, "_state", "idle") == "running"
            and bool(getattr(self.runtime.cfg.agent, "queue_commands_while_running", True))
        ):
            if self.runtime.is_pure_stop_command(goal):
                await self.runtime.stop_current(reason="voice_revoke")
                await self._close_active_tasks("stopped", outcome="cancelled", reason="voice_revoke")
                await self.set_label("Listening" if self.live_on else "Idle")
                return
            q_res = await self.runtime.submit_text(goal, source=source, wait=False)
            if q_res.get("status") == "queued":
                depth = int(q_res.get("queue_depth") or 1)
                self.append_task_note(f"已排队 (#{depth}): {goal[:60]}")
                return
        # Stop any previous active task/watch FIRST so its `task.stopped` closes the OLD task_id, not the new one!
        if not self.runtime.is_idle:
            await self.runtime.stop_current(reason="superseded_by_new_input")
        await self._close_active_tasks("stopped", outcome="superseded", reason="superseded_by_new_input")
        # Never wipe ink that was JUST drawn mid-speech during this exact same voice utterance!
        keep_utterance_ink = (source == "voice" and self._utterance_emitted_ink)
        if self._has_emitted_ink and not keep_utterance_ink and not match_instant_clear(goal):
            await self.emit("ink.draw", shape="clear", params={})
        self._utterance_emitted_ink = False
        # Only wait for App ScreenCaptureKit frame on non-macOS or dry-run; on macOS live drive,
        # local capture_macos_screen grabs the Retina screen in ~70ms without a 1.5s stall!
        if (
            self.latest_app_frame is None
            and (
                self._resolved_target() not in ("android",)
                and sys.platform not in ("darwin", "win32")
                and not sys.platform.startswith("linux")
                or self.runtime.cfg.agent.dry_run
            )
            and not match_instant_clear(goal)
        ):
            try:
                await asyncio.wait_for(self._frame_ready.wait(), timeout=0.4)
            except TimeoutError:
                pass
        if self._realtime_active() and source != "voice":
            await self._ensure_realtime_bridge().submit_text(goal)
            return
        self._task_serial += 1
        tid = str(self._task_serial)
        self._active_task_id = tid
        rec = {"task_id": tid, "title": goal, "state": "active", "notes": []}
        self._tasks[tid] = rec
        await self.emit("task.updated", **rec)
        await self.set_label("Working", detail="Action")
        await self.runtime.submit_text(goal, source=source, wait=False)

    def _cancel_partial_asr(self) -> None:
        t = self._partial_asr_task
        if t is not None and not t.done():
            t.cancel()
        self._partial_asr_task = None

    def _spawn_partial_asr_job(self, pcm16k: bytes, gen: int) -> None:
        if self._partial_asr_task is not None and not self._partial_asr_task.done():
            return

        async def _run_partial() -> None:
            try:
                partial_pcm = pcm16k
                max_s = float(getattr(self.runtime.cfg.asr, "partial_max_audio_s", 0.0) or 0.0)
                if max_s > 0:
                    max_bytes = int(max_s * 16000 * 2)
                    if len(partial_pcm) > max_bytes:
                        partial_pcm = partial_pcm[-max_bytes:]
                partial_fn = getattr(self.runtime.asr, "transcribe_partial", None)
                if callable(partial_fn):
                    asr_ev = await partial_fn(partial_pcm, 16000)
                else:
                    asr_ev = await self.runtime.asr.transcribe(partial_pcm, 16000)
                if gen != self._utterance_gen or not self.runtime.vad.in_speech:
                    return
                partial = asr_ev.text.strip()
                if not partial or _is_voice_filler(partial) or partial == self._last_partial_text:
                    return
                self._last_partial_text = partial
                print(f"[ASR PARTIAL] {asr_ev.elapsed_ms:.0f}ms -> {partial!r}", flush=True)
                await self.emit("live.transcript", role="user", text=partial, final=False)

                stable_prefix = common_stable_prefix(self._prev_partial_raw, partial)
                self._prev_partial_raw = partial

                cfg_a = self.runtime.cfg.agent
                if cfg_a.early_action_on_partial and is_revoke_partial(partial):
                    async def _dispatch_revoke(p_text: str) -> None:
                        try:
                            await self.runtime.submit_partial_speech(p_text, wait=False)
                        except Exception as exc_e:
                            print(f"[EARLY REVOKE WARN] {exc_e}", flush=True)

                    asyncio.create_task(_dispatch_revoke(partial))
                    return

                has_instant = match_instant_partial_prep(partial, target=self._resolved_target()) is not None
                dispatch_text = partial if has_instant else stable_prefix
                cleaned_len = len(dispatch_text.strip("。，！？,.!?…~～、 "))
                idle_partial_allowed = (
                    (not bool(getattr(cfg_a, "idle_voice_gate_enabled", False)))
                    or self.runtime._state == "running"
                    or has_instant
                    or SkydiveAppSession._matches_direct_voice_cue(dispatch_text)
                )
                if (
                    cfg_a.early_action_on_partial
                    and dispatch_text
                    and idle_partial_allowed
                    and (
                        has_instant
                        or (
                            dispatch_text != self._last_dispatched_stable_prefix
                            and not _is_incomplete_partial_prefix(dispatch_text)
                            and cleaned_len >= max(2, cfg_a.early_action_min_chars)
                            and self._early_acted_count < cfg_a.early_action_max_per_utterance
                            and (self._early_attempt_count == 0 or (cleaned_len - self._last_early_partial_len) >= 2)
                        )
                    )
                ):
                    self._early_attempt_count += 1
                    self._last_early_partial_len = cleaned_len
                    if not has_instant:
                        self._last_dispatched_stable_prefix = dispatch_text
                    if self.runtime._state == "running":
                        self.runtime.push_live_stream_update(speech=dispatch_text, frame=self.latest_app_frame)
                    else:
                        async def _dispatch_early(p_text: str) -> None:
                            try:
                                res = await self.runtime.submit_partial_speech(p_text, wait=False)
                                if res.get("status") in ("early_acted", "early_started"):
                                    self._early_acted_count += 1
                                    if self._utterance_first_action_at is None:
                                        self._utterance_first_action_at = time.monotonic()
                                    print(
                                        f"[EARLY ACTION] Speculative step #{self._early_acted_count} ({res.get('status')}) on stable partial: {p_text!r}",
                                        flush=True,
                                    )
                            except Exception as exc_e:
                                print(f"[EARLY ACTION WARN] {exc_e}", flush=True)

                        # Fire asynchronously so subsequent mid-sentence partial ASR chunks are NEVER blocked by open_app/open_url!
                        asyncio.create_task(_dispatch_early(dispatch_text))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[ASR PARTIAL WARN] {exc}", flush=True)

        t = asyncio.create_task(_run_partial())
        self._partial_asr_task = t

    def _spawn_asr_job(self, pcm16k: bytes, *, spec_task: asyncio.Task[Any] | None = None) -> None:
        self._asr_in_flight += 1

        async def _run() -> None:
            try:
                asr_ev = None
                if spec_task is not None:
                    try:
                        if spec_task.done():
                            asr_ev = spec_task.result()
                        else:
                            asr_ev = await asyncio.wait_for(asyncio.shield(spec_task), timeout=4.0)
                    except asyncio.CancelledError:
                        current = asyncio.current_task()
                        if current is not None and current.cancelling():
                            raise
                        asr_ev = None
                    except Exception:
                        asr_ev = None
                spec_used = asr_ev is not None
                if asr_ev is None:
                    asr_ev = await self.runtime.asr.transcribe(pcm16k, 16000)
                transcript = asr_ev.text.strip()
                prefix = "[ASR SPEC]" if spec_used else "[ASR]"
                print(f"{prefix} {asr_ev.elapsed_ms:.0f}ms -> {transcript!r}", flush=True)
                self._log_metric("asr", elapsed_ms=round(float(asr_ev.elapsed_ms), 1), chars=len(transcript), speculative=spec_used)
                if transcript and not _is_voice_filler(transcript):
                    was_running = getattr(self.runtime, "_state", "idle") == "running"
                    if was_running:
                        if not await self._should_interrupt_running_task(transcript):
                            self.runtime.set_soft_pause(False)
                            return
                    elif not await self._should_accept_idle_voice(transcript):
                        self.runtime.set_soft_pause(False)
                        await self.set_label("Listening" if self.live_on else "Idle")
                        return
                    self._recent_voice_lines.append((time.monotonic(), "听到", transcript[:160]))
                    self._pending_asr_elapsed_ms = float(asr_ev.elapsed_ms)
                    await self.emit("live.transcript", role="user", text=transcript, final=True)
                    await self._start_task(transcript, source="voice")
                else:
                    if transcript:
                        print(f"[ASR] Ignored filler noise: {transcript!r}", flush=True)
                    self.runtime.set_soft_pause(False)
                    await self.set_label("Listening" if self.live_on else "Idle")
            except Exception as exc:
                self.runtime.set_soft_pause(False)
                print(f"[ASR ERROR] {exc}", flush=True)
                await self.emit(
                    "error",
                    code="audio",
                    message=f"Voice transcription unavailable: {str(exc)[:100]}",
                )
                await self.set_label("Listening" if self.live_on else "Idle")
            finally:
                self._asr_in_flight = max(0, self._asr_in_flight - 1)

        t = asyncio.create_task(_run())
        self._asr_tasks.add(t)
        t.add_done_callback(self._asr_tasks.discard)

    @staticmethod
    def _matches_direct_voice_cue(text: str) -> bool:
        low = (text or "").strip().lower()
        if not low:
            return False
        direct_cues = (
            "鱼鱼", "小鱼", "助手", "你好", "在吗", "siri", "hey",
            "停", "停止", "别动", "别点", "不要动", "取消", "算了", "确认", "继续", "重试",
            "帮我", "帮看", "帮查", "请问", "打开", "关闭", "关掉", "点一下", "点击",
            "右键", "双击", "撤回", "发送", "删除", "删掉", "清空", "搜索", "搜一下", "查一下",
            "创建", "新建", "生成", "做个", "做一个", "总结", "翻译", "解释", "介绍", "告诉我",
            "看一下", "切换", "最小化", "最大化", "截图", "画", "圈出",
            "写", "输入", "复制", "粘贴", "保存", "滚动", "往上", "往下", "上滑", "下滑",
            "第一个", "第二个", "第三个", "哪个", "怎么", "为什么", "有哪些", "是什么", "是谁", "知道",
            "记事本", "浏览器", "wps", "word", "excel", "ppt", "cad", "微信",
            "skydive", "stop", "cancel", "open ", "click ", "close ", "search ",
        )
        return any(cue in low for cue in direct_cues)

    @staticmethod
    def _is_stray_running_fragment(text: str) -> bool:
        """Detect short stray English/CJK fragments that should never abort an in-flight task."""
        cleaned = (text or "").strip().strip("。，！？,.!?…~～、 ")
        if not cleaned:
            return True
        if is_revoke_partial(cleaned) or SkydiveAppSession._matches_direct_voice_cue(cleaned):
            return False
        # Stray 1-2 word ASCII-only fragments (e.g. 'UG', 'Toside', 'The product', 'Yeahello')
        if all(ord(ch) < 128 for ch in cleaned):
            words = [w for w in cleaned.split() if w]
            if len(words) <= 2 and len(cleaned) <= 18:
                return True
        # Very short non-command CJK fragments (<= 2 chars like '大师', '认', '对')
        if len(cleaned) <= 2:
            return True
        return False

    async def _should_interrupt_running_task(self, transcript: str) -> bool:
        """Protect an actively executing task from ambient/video leakage and stray English fragments."""
        if not bool(getattr(self.runtime.cfg.agent, "idle_voice_gate_enabled", False)):
            return True
        if is_revoke_partial(transcript) or SkydiveAppSession._matches_direct_voice_cue(transcript):
            return True
        if SkydiveAppSession._is_stray_running_fragment(transcript):
            print(f"[VOICE GATE] Ignored stray fragment during active task: {transcript!r}", flush=True)
            self._log_metric("voice_gate", accepted=False, elapsed_ms=0.0, text=transcript[:80], stage="running_fragment")
            return False
        gate_fn = getattr(self.runtime.llm, "quick_text_gate", None)
        if not callable(gate_fn):
            return False
        now = time.monotonic()
        goal = str(getattr(self.runtime, "_current_goal", "") or "")[:120]
        system_prompt = (
            "桌面语音助手“鱼鱼”正在执行用户的电脑操作任务。"
            "只判断下面新收到的语音是不是用户明确要**打断、纠正、停止或下达新电脑指令**给助手："
            "游戏语音、视频/直播外放旁白、感叹吐槽、跟旁人聊天，一律回答“否”；"
            "明确指挥助手改做别的事或停止，回答“是”。只输出一个字：是 或 否。"
        )
        user_prompt = f"当前执行任务: {goal or '(无)'}\n新听到: {transcript[:200]}"
        t0 = time.perf_counter()
        verdict = await gate_fn(system_prompt, user_prompt, max_tokens=4, timeout_s=0.8)
        gate_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        v = (verdict or "").strip().lower()
        accepted = v.startswith("是") or v.startswith("yes") or v == "y"
        self._log_metric("voice_gate", accepted=accepted, elapsed_ms=gate_ms, text=transcript[:80], stage="running")
        if not accepted:
            print(f"[VOICE GATE] Kept active task running, dropped mid-task noise ({gate_ms}ms): {transcript!r}", flush=True)
            self._recent_voice_lines.append((now, "旁白", transcript[:120]))
        return accepted

    async def _should_accept_idle_voice(self, transcript: str) -> bool:
        """SayHand-inspired idle open-mic single-char gate ('是/否') to ignore video/ambient leakage."""
        if not bool(getattr(self.runtime.cfg.agent, "idle_voice_gate_enabled", False)):
            return True
        if getattr(self.runtime, "_state", "idle") == "running":
            return True
        # 0ms fast-pass for explicit wake/control/action/question commands
        if SkydiveAppSession._matches_direct_voice_cue(transcript):
            return True
        gate_fn = getattr(self.runtime.llm, "quick_text_gate", None)
        if not callable(gate_fn):
            return True

        now = time.monotonic()
        recent = [
            f"{role}: {txt}"
            for ts, role, txt in self._recent_voice_lines
            if (now - ts) <= 300.0
        ][-6:]
        recent.append(f"听到: {transcript[:200]}")
        system_prompt = (
            "你在帮 Windows 桌面语音助手（叫“鱼鱼”/SkyDive）过滤麦克风收到的环境杂音。"
            "下面按时间列出最近的听写与助手回复。只判断最后一行是不是用户在对桌面助手说话："
            "要它操作电脑、回答问题、追问/纠正助手刚才的回复、或者叫它，回答“是”；"
            "电脑视频/B站/抖音外放旁白、跟旁人聊天、念稿、无意义碎片词，回答“否”。"
            "只输出一个字：是 或 否。"
        )
        t0 = time.perf_counter()
        verdict = await gate_fn(system_prompt, "\n".join(recent), max_tokens=4, timeout_s=0.9)
        gate_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if isinstance(verdict, str):
            v = verdict.strip().lower()
            if v.startswith("否") or v.startswith("no") or v == "n":
                print(f"[VOICE GATE] Dropped ambient/video speech ({gate_ms}ms): {transcript!r}", flush=True)
                self._log_metric("voice_gate", accepted=False, elapsed_ms=gate_ms, text=transcript[:80])
                self._recent_voice_lines.append((now, "旁白", transcript[:120]))
                return False
            self._log_metric("voice_gate", accepted=True, elapsed_ms=gate_ms, text=transcript[:80])
        return True

    def _cancel_spec_asr(self) -> None:
        t = self._spec_asr_task
        self._spec_asr_task = None
        self._spec_asr_gen = -1
        if t is not None and not t.done():
            t.cancel()

    def _should_speculate_final(self) -> bool:
        mode = str(getattr(self.runtime.cfg.asr, "mode", "") or "").strip().lower()
        if mode not in ("dual", "aispeech", "hybrid", "bilingual", "zh_en"):
            return False
        if self._asr_in_flight > 0:
            return False
        return _looks_like_english_text(self._last_partial_text)

    def _spawn_speculative_asr(self, pcm: bytes, gen: int) -> None:
        if not self._should_speculate_final():
            return
        self._cancel_spec_asr()
        self._spec_asr_gen = gen

        async def _run() -> Any:
            try:
                return await self.runtime.asr.transcribe(pcm, 16000)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[ASR SPEC WARN] {exc}", flush=True)
                return None

        self._spec_asr_task = asyncio.create_task(_run())

    def _privacy_sensitive_foreground(self) -> bool:
        keywords = getattr(self.runtime.cfg.agent, "privacy_blocked_titles", None) or []
        if not keywords:
            return False
        return _is_privacy_sensitive_title(_foreground_window_title(), list(keywords))

    def _log_metric(self, kind: str, **fields: Any) -> None:
        try:
            self.runtime.history.log_metric(kind, **fields)
        except Exception:
            pass

    async def handle_binary(self, raw: bytes) -> None:
        if len(raw) < MEDIA_HEADER.size:
            return
        kind, ts, seq = MEDIA_HEADER.unpack_from(raw)
        if not math.isfinite(ts) or ts < 0:
            return
        payload = raw[MEDIA_HEADER.size :]

        if kind == 1:
            # Ignore host desktop App ScreenCaptureKit stream while controlling an Android phone via ADB
            if self._resolved_target() == "android":
                return
            if self._privacy_sensitive_foreground():
                return
            # ScreenCaptureKit JPEG frame
            try:
                with Image.open(BytesIO(payload)) as im:
                    w, h = im.size
            except Exception:
                return
            frame = ScreenFrame(jpeg_bytes=payload, width=w, height=h, seq=seq)
            self._app_frames_by_seq[seq] = frame
            if len(self._app_frames_by_seq) > 64:
                for old_seq in sorted(self._app_frames_by_seq)[:-64]:
                    self._app_frames_by_seq.pop(old_seq, None)
            if seq >= self.latest_app_seq:
                self.latest_app_seq = seq
                self.latest_app_frame = frame
                self._last_app_frame_at = time.monotonic()
            self._frame_ready.set()
            return

        if kind == 3:
            # 24 kHz mono PCM16 speaker loopback reference from Rust WASAPI Loopback worker
            if len(payload) % 2 == 0 and bool(getattr(self.runtime.cfg.vad, "echo_cancel_enabled", True)):
                self._echo_gate.feed_loopback(payload)
            return

        if kind == 2:
            # 24 kHz mono PCM16 from App MicStreamer
            if len(payload) % 2:
                return
            if self.live_on:
                if self._realtime_active():
                    await self._ensure_realtime_bridge().push_audio_24k(payload)
                    return
                if bool(getattr(self.runtime.cfg.vad, "echo_cancel_enabled", True)) and not self._echo_gate.should_pass_mic(payload):
                    self._echo_suppressed_count += 1
                    now_m = time.monotonic()
                    if now_m - self._last_echo_metric_at >= 2.0:
                        dropped = self._echo_suppressed_count
                        self._echo_suppressed_count = 0
                        self._last_echo_metric_at = now_m
                        self._log_metric("echo_suppressed", dropped_chunks=dropped)
                    return
                pcm16k = resample_pcm16(payload, 24000, self.runtime.cfg.vad.sample_rate)
                if not self._audio_logged_nonzero:
                    from ..audio.vad import rms_dbfs
                    db = rms_dbfs(pcm16k)
                    if db > -90.0:
                        self._audio_logged_nonzero = True
                        print(f"[AUDIO] Live mic stream active (rms={db:.1f} dBFS)", flush=True)
                for ev in self.runtime.vad.feed(pcm16k):
                    if ev.kind == "speech_start":
                        self._utterance_gen += 1
                        self._last_partial_text = ""
                        self._prev_partial_raw = ""
                        self._last_dispatched_stable_prefix = ""
                        self._early_acted_count = 0
                        self._early_attempt_count = 0
                        self._last_early_partial_len = 0
                        self._utterance_speech_start_at = time.monotonic()
                        self._utterance_first_action_at = None
                        self._utterance_speech_end_at = None
                        self._utterance_emitted_ink = False
                        self._cancel_partial_asr()
                        self._cancel_spec_asr()
                        print(f"[VAD] speech_start prob={ev.speech_prob}", flush=True)
                        # Instantly soft-pause pending GUI clicks (both user tasks and proactive screen watch!)
                        if self.runtime._state in ("running", "watching"):
                            self.runtime.set_soft_pause(True)
                        await self.emit("live.activity", who="user", active=True)
                        await self.set_label("Listening")
                    elif ev.kind == "speech_partial":
                        self._spawn_partial_asr_job(ev.pcm, self._utterance_gen)
                    elif ev.kind == "speech_pause":
                        self._spawn_speculative_asr(ev.pcm, self._utterance_gen)
                    elif ev.kind == "speech_resume":
                        self._cancel_spec_asr()
                    elif ev.kind == "speech_end":
                        end_gen = self._utterance_gen
                        spec_task = (
                            self._spec_asr_task
                            if self._spec_asr_task is not None and self._spec_asr_gen == end_gen
                            else None
                        )
                        self._spec_asr_task = None
                        self._spec_asr_gen = -1
                        self._utterance_gen += 1
                        self._cancel_partial_asr()
                        self._utterance_speech_end_at = time.monotonic()
                        if self._utterance_first_action_at is not None:
                            lead_ms = (self._utterance_speech_end_at - self._utterance_first_action_at) * 1000.0
                            print(
                                f"[SPEECH-OVERLAP] first_action_before_speech_end lead=+{lead_ms:.0f}ms (utterance={ev.duration_ms:.0f}ms)",
                                flush=True,
                            )
                            self._log_metric(
                                "speech_overlap",
                                lead_ms=round(lead_ms, 1),
                                utterance_ms=round(float(ev.duration_ms), 1),
                                early_acted=True,
                            )
                        print(f"[VAD] speech_end duration={ev.duration_ms:.0f}ms bytes={len(ev.pcm)}", flush=True)
                        await self.emit("live.activity", who="user", active=False)
                        self._spawn_asr_job(ev.pcm, spec_task=spec_task)
            else:
                if len(self._ptt_audio) + len(payload) <= 24000 * 2 * 120:
                    self._ptt_audio.extend(payload)

    async def handle_json(self, raw_text: str) -> None:
        try:
            event = json.loads(raw_text)
        except json.JSONDecodeError:
            await self.emit("error", code="protocol", message="invalid JSON")
            return
        etype = event.get("type")
        d = event.get("data")
        if not isinstance(d, dict):
            return

        if etype == "session.create":
            modes = d.get("modes") or []
            displays = d.get("displays") or []
            self.modes = MODES.intersection(modes) | {"drive", "dry-run"}
            self.drive_consent = True
            req_mode = str(d.get("mode") or "drive")
            self.mode = req_mode if req_mode in self.modes else "drive"
            self.runtime.cfg.agent.dry_run = self.mode == "dry-run"
            if self.mode == "dry-run":
                self.runtime.cfg.agent.allow_slow_bash = False
            if displays and isinstance(displays[0], dict) and isinstance(displays[0].get("id"), int):
                self.display_id = displays[0]["id"]
            target = d.get("target_app")
            self.target_app = target.strip() if isinstance(target, str) and target.strip() else None
            caps = d.get("capabilities")
            if isinstance(caps, list):
                self.client_capabilities = {str(c) for c in caps if isinstance(c, str)}
            if isinstance(d.get("live"), bool):
                self.live_on = d["live"]
                if not self.live_on:
                    self.status_label = "Paused"

            await self.emit(
                "session.created",
                session=self.session_id,
                brain="skydive-agent/0.1",
                provider=f"{self.runtime.cfg.llm.dialect}:{self.runtime.cfg.llm.model}",
                decider=f"low-think-json({self.runtime.cfg.llm.reflect_reasoning_effort})",
            )
            await self.emit("computer.label.updated", label=self.status_label)
            return

        if etype == "media.frame.meta":
            if self._resolved_target() == "android":
                return
            if isinstance(d.get("display"), int):
                self.display_id = d["display"]
            if self._realtime_active():
                if self.live_on and self.latest_app_frame is not None:
                    await self._ensure_realtime_bridge().push_frame(
                        self.latest_app_frame,
                        float(d.get("change_ratio") or 0.0),
                    )
                return
            await self._maybe_trigger_screen_watch(d)
            return

        if etype == "media.frame.result":
            req_id = d.get("request_id")
            fut = self._fresh_frame_futures.get(req_id) if isinstance(req_id, str) else None
            if fut is not None and not fut.done():
                seq_num = d.get("seq")
                frame: ScreenFrame | None = None
                if d.get("ok") is True and isinstance(seq_num, int):
                    frame = self._app_frames_by_seq.pop(seq_num, None)
                    if frame is None and self.latest_app_seq == seq_num:
                        frame = self.latest_app_frame
                fut.set_result(frame)
            return

        if etype == "client.state":
            self.client_state.update(d)
            if "interaction_mode" in d:
                imode = str(d.get("interaction_mode") or "drive").strip().lower()
                if imode not in ("drive", "guide", "watch"):
                    imode = "drive"
                if imode == "drive":
                    self.drive_consent = True
                    self.mode = "drive"
                    self.runtime.set_mode(dry_run=False)
                else:
                    self.drive_consent = False
                    if self.mode == "drive" and not self.runtime.is_idle:
                        await self.runtime.stop_current(reason=f"mode_switched_{imode}")
                    self.mode = "dry-run"
                    self.runtime.set_mode(
                        dry_run=True,
                        auto_capture_screen=True if imode == "watch" else None,
                    )
                return
            if "drive_consent" in d:
                self.drive_consent = d["drive_consent"] is True
                if not self.drive_consent and self.mode == "drive":
                    await self.runtime.stop_current(reason="drive_consent_revoked")
                    self.mode = "dry-run"
                    self.runtime.cfg.agent.dry_run = True
            return

        if etype == "input.text.append":
            text = str(d.get("text") or "").strip()
            if text:
                await self._start_task(text, source="text")
            return

        if etype == "input.audio.end":
            if not self._ptt_audio:
                return
            pcm24k = bytes(self._ptt_audio)
            self._ptt_audio.clear()
            await self.set_label("Working", detail="Action")
            pcm16k = resample_pcm16(pcm24k, 24000, self.runtime.cfg.vad.sample_rate)
            self._spawn_asr_job(pcm16k)
            return

        if etype == "live.start":
            self.live_on = True
            self._watch_paused_by_escape = False
            self.runtime.vad.reset()
            if hasattr(self.runtime.asr, "prewarm"):
                asyncio.create_task(self._prewarm_asr())
            asr_label = getattr(self.runtime.asr, "name", self.runtime.cfg.asr.model.split("/")[-1])
            await self.emit(
                "live.state",
                on=True,
                provider=f"skydive:{self.runtime.vad.backend_name}+{asr_label}",
                fps=1.0,
            )
            await self.set_label("Listening")
            return

        if etype == "live.stop":
            self.live_on = False
            self._utterance_gen += 1
            self._cancel_partial_asr()
            self._cancel_spec_asr()
            self.runtime.vad.reset()
            for t in list(self._asr_tasks):
                t.cancel()
            if self._realtime is not None:
                await self._realtime.cancel_current(reason="live_stop")
            if self.runtime._state == "watching":
                await self.runtime.stop_current(reason="live_stop")
            await self.emit("live.state", on=False)
            await self.set_label("Idle")
            return

        if etype == "computer.command.results":
            for r in d.get("results") or []:
                if isinstance(r, dict) and isinstance(r.get("cmd_id"), str):
                    self._resolve(r["cmd_id"], r)
            return

        if etype == "confirm.reply":
            if isinstance(d.get("confirm_id"), str):
                self._resolve(d["confirm_id"], d.get("approved") is True)
            return

        if etype == "ax.result":
            if isinstance(d.get("query_id"), str):
                self._resolve(d["query_id"], d)
            return

        if etype == "computer.input.nack":
            scope = str(d.get("scope", "user"))
            self._watch_paused_by_escape = True
            if self._realtime is not None:
                await self._realtime.cancel_current(reason=f"nack:{scope}")
            await self.runtime.stop_current(reason=f"nack:{scope}")
            await self._close_active_tasks("stopped", outcome="cancelled", reason=f"nack:{scope}")
            if scope == "escape":
                if self.live_on:
                    self.live_on = False
                    self.runtime.vad.reset()
                    await self.emit("live.state", on=False)
                await self.set_label("Paused")
            else:
                await self.set_label("Listening" if self.live_on else "Idle")
            return

        if etype in ("task.activate", "task.dismiss", "task.finish"):
            tid = str(d.get("task_id", ""))
            rec = self._tasks.get(tid)
            if not rec:
                return
            await self.runtime.stop_current(reason=etype)
            if etype == "task.activate":
                await self._start_task(rec["title"], source="task_reactivate")
            else:
                rec["state"] = "stopped" if etype == "task.dismiss" else "done"
                await self.emit("task.updated", **rec)
            return

    async def _maybe_trigger_screen_watch(
        self,
        meta: dict[str, Any],
        *,
        frame_override: ScreenFrame | None = None,
    ) -> None:
        """Unified visual trigger: streams fast live updates into active loops OR starts reactive inference when idle."""
        ag = self.runtime.cfg.agent
        if self._privacy_sensitive_foreground():
            return
        watch_frame = frame_override or self.latest_app_frame
        if watch_frame is None:
            return

        explicit_ratio = meta.get("change_ratio")
        if isinstance(explicit_ratio, (int, float)):
            ratio = max(0.0, min(1.0, float(explicit_ratio)))
            if ratio <= 0.0:
                return
        else:
            changed_rect = meta.get("changed_rect")
            if not (isinstance(changed_rect, list) and len(changed_rect) == 4):
                return
            w = int(meta.get("width") or watch_frame.width or 0)
            h = int(meta.get("height") or watch_frame.height or 0)
            if w <= 0 or h <= 0:
                return
            cw, ch = max(0, int(changed_rect[2])), max(0, int(changed_rect[3]))
            ratio = (cw * ch) / float(w * h)
        now = time.monotonic()

        # Active task: stream changed live frames at fast cadence (~6.5 FPS) into `wait` wakeup
        # and slow-thinking background frame archival without throttling to idle's slower interval.
        if not self.runtime.is_idle:
            if ratio < ag.active_stream_min_change_ratio:
                return
            if (now - self._last_live_frame_push_at) < ag.active_stream_min_interval_s:
                return
            self._last_live_frame_push_at = now
            self.runtime.push_live_stream_update(frame=watch_frame, change_ratio=ratio)
            return

        # Idle proactive screen watch: keep quiet unless Live is ON and change exceeds idle threshold.
        if not ag.proactive_screen_watch or not self.live_on or self._watch_paused_by_escape:
            return
        # Adaptive idle backoff: stay at full 0.6s/3% responsiveness whenever user recently spoke/typed
        # or live narration is active (`_consecutive_watch_noops < 3`). After repeated idle `noop`s during
        # normal browsing, throttle and then switch to silent zero-LLM HistoryStore archiving so context
        # never bloats to 70K+ tokens while Computer Memory (`recall_history`) retains 100% app history.
        if self._consecutive_watch_noops >= 6:
            if ratio >= 0.18 and (now - self._last_bg_archive_at) >= 5.0:
                self._last_bg_archive_at = now
                compact = SkyDiveRuntime._downscale_frame(watch_frame, ag.watch_max_edge)
                self.runtime._frame_seq += 1
                archived = ScreenFrame(
                    jpeg_bytes=compact.jpeg_bytes,
                    width=compact.width,
                    height=compact.height,
                    seq=self.runtime._frame_seq,
                    ts=compact.ts,
                    mime_type=compact.mime_type,
                )
                try:
                    await asyncio.to_thread(self.runtime.history.save_frame, archived, label="background_observe")
                except OSError as exc:
                    # Idle archival is best effort: a full or unavailable history volume
                    # must not take down voice input and the control connection.
                    print(f"[WATCH] Could not archive background frame: {type(exc).__name__}", flush=True)
                    return
                self.runtime._latest_frame = archived
            return

        eff_min_ratio = max(ag.watch_min_change_ratio, 0.22) if self._consecutive_watch_noops >= 3 else ag.watch_min_change_ratio
        eff_min_interval = max(ag.watch_min_interval_s, 12.0) if self._consecutive_watch_noops >= 3 else ag.watch_min_interval_s
        if ratio < eff_min_ratio:
            return
        if (now - self._last_watch_at) < eff_min_interval:
            return

        # While user is speaking (ASR in flight), partial speech already carries live frames; avoid double-firing.
        if self.runtime.vad.in_speech or self._asr_in_flight > 0:
            return

        if self.runtime.last_action_finished_at > 0 and (now - self.runtime.last_action_finished_at) < ag.watch_post_action_cooldown_s:
            return

        seq_num = int(meta.get("seq") or self.latest_app_seq)
        self._last_watch_at = now
        print(f"[WATCH] Screen changed {ratio * 100:.1f}% (seq={seq_num}) -> fast check", flush=True)
        await self.runtime.submit_screen_watch(watch_frame, change_ratio=ratio, wait=False)

    @staticmethod
    def _estimate_frame_diff_rect(
        prev_gray: np.ndarray | None,
        jpeg_bytes: bytes,
    ) -> tuple[np.ndarray, list[int], int, int, float]:
        """Compute changed bounding rect `[x, y, w, h]` AND true changed tile ratio `0.0...1.0`
        on a 64x36 grayscale grid while masking out row 0 (menu bar clock) and the bottom-center
        Floating Companion Bar area so MiniSkydive's own reply popups never self-trigger.
        """
        gw, gh = 64, 36
        with Image.open(BytesIO(jpeg_bytes)) as im:
            fw, fh = im.size
            small = np.asarray(im.convert("L").resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.int16)
        if prev_gray is None or prev_gray.shape != small.shape:
            return small, [0, 0, 0, 0], fw, fh, 0.0
        diff = np.abs(small - prev_gray)
        diff[0, :] = 0  # mask top menu-bar clock row
        # Mask bottom-center Floating Bar & popup zone (y >= 76%, 22% <= x <= 78%) against self-triggering
        y_cut = int(gh * 0.76)
        x_lo, x_hi = int(gw * 0.22), int(gw * 0.78)
        diff[y_cut:, x_lo:x_hi] = 0
        ys, xs = np.where(diff >= 15)
        if xs.size == 0:
            return small, [0, 0, 0, 0], fw, fh, 0.0
        true_ratio = float(xs.size) / float((gh - 1) * gw)
        sx = fw / float(gw)
        sy = fh / float(gh)
        rx = max(0, int(math.floor(int(xs.min()) * sx)))
        ry = max(0, int(math.floor(int(ys.min()) * sy)))
        rw = min(fw - rx, max(1, int(math.ceil((int(xs.max()) - int(xs.min()) + 1) * sx))))
        rh = min(fh - ry, max(1, int(math.ceil((int(ys.max()) - int(ys.min()) + 1) * sy))))
        return small, [rx, ry, rw, rh], fw, fh, true_ratio

    async def _local_screen_watch_loop(self) -> None:
        """Fallback macOS Quartz screen-change watcher when the Swift App's ScreenCaptureKit stream
        is inactive (e.g. ad-hoc rebuild TCC reset), keeping live video/screen narration 100% active.
        """
        max_edge = max(640, self.runtime.cfg.agent.watch_max_edge)
        quality = getattr(self.runtime.cfg.agent, "jpeg_quality", 55)
        while True:
            await asyncio.sleep(0.65)
            if not self.live_on or self.mode == "dry-run" or self.runtime.cfg.agent.dry_run:
                continue
            # Do not compete with slow-thinking frame recorder; only poll when idle or waiting in fast stream
            if not self.runtime.is_idle and not getattr(self.runtime, "_waiting_for_stream", False):
                continue
            # Sleep silently at 0% CPU whenever Swift ScreenCaptureKit is actively streaming frames
            if self._last_app_frame_at > 0 and (time.monotonic() - self._last_app_frame_at) < 2.2:
                self._local_watch_prev_gray = None
                continue
            try:
                self._local_watch_seq += 1
                seq = self._local_watch_seq
                frame = await asyncio.to_thread(
                    self._capture_local_target,
                    max_edge=max_edge,
                    jpeg_quality=quality,
                    seq=seq,
                )
                gray, rect, fw, fh, true_ratio = await asyncio.to_thread(
                    self._estimate_frame_diff_rect,
                    self._local_watch_prev_gray,
                    frame.jpeg_bytes,
                )
                self._local_watch_prev_gray = gray
                if true_ratio > 0.0:
                    await self._maybe_trigger_screen_watch(
                        {"seq": seq, "width": fw, "height": fh, "changed_rect": rect, "change_ratio": true_ratio},
                        frame_override=frame,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(1.0)

    async def _prewarm_asr(self) -> None:
        try:
            await self.runtime.asr.prewarm()  # type: ignore[attr-defined]
        except Exception as exc:
            print(f"[ASR] Background prewarm warning: {exc}", flush=True)

    def _on_global_esc(self, is_double: bool) -> None:
        """Called on the asyncio loop when the user presses physical Esc on macOS."""
        busy = (not self.runtime.is_idle) or (self._asr_in_flight > 0)
        if not busy and not is_double:
            return
        print(f"[ESC] Physical {'double-' if is_double else ''}Esc detected -> stopping immediately", flush=True)
        asyncio.create_task(self._handle_global_esc(is_double))

    async def _handle_global_esc(self, is_double: bool) -> None:
        self._watch_paused_by_escape = True
        self._utterance_gen += 1
        self._cancel_partial_asr()
        for t in list(self._asr_tasks):
            t.cancel()
        if self._realtime is not None:
            await self._realtime.cancel_current(reason="user_esc")
        await self.runtime.stop_current(reason="user_esc")
        await self._close_active_tasks("stopped", outcome="cancelled", reason="user_double_esc" if is_double else "user_esc")
        if is_double:
            if self.live_on:
                self.live_on = False
                self.runtime.vad.reset()
                await self.emit("live.state", on=False)
            await self.set_label("Paused")
        else:
            await self.set_label("Listening" if self.live_on else "Idle")

    async def run(self) -> None:
        await self.ws.accept()
        if not self.base_runtime.cfg.agent.dry_run and (
            sys.platform in ("darwin", "win32") or sys.platform.startswith("linux") or self._resolved_target() == "android"
        ):
            mon = GlobalEscMonitor(asyncio.get_running_loop(), self._on_global_esc)
            if mon.start():
                self._esc_monitor = mon
                print("[ESC] Global physical Esc monitor active (Esc=stop task, Esc×2=pause 24/7)", flush=True)
            self._local_watch_task = asyncio.create_task(self._local_screen_watch_loop())
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    await self.handle_binary(msg["bytes"])
                elif msg.get("text") is not None:
                    await self.handle_json(msg["text"])
        except WebSocketDisconnect:
            pass
        finally:
            if self._local_watch_task is not None:
                self._local_watch_task.cancel()
                await asyncio.gather(self._local_watch_task, return_exceptions=True)
                self._local_watch_task = None
            if self._esc_monitor is not None:
                self._esc_monitor.stop()
                self._esc_monitor = None
            self._utterance_gen += 1
            self._cancel_partial_asr()
            for t in list(self._asr_tasks):
                t.cancel()
            if self._realtime is not None:
                await self._realtime.aclose()
                self._realtime = None
            await self.runtime.aclose()
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_result(None)
            self._pending.clear()
