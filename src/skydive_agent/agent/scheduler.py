"""YU-PERF-3.1 Gate 1 v1.2 Priority Scheduler (P0–P5) and 8-stage Full Trace Recorder.

Enforces:
- Strict priority classes: P0 Cancel > P1 User/NewTask > P2 SafetyConfirm > P3 ForegroundExec > P4 BgPlan > P5 Learning
- Independent P0 interrupt channel with monotonic revision++ & broadcast cancellation
- Background P4/P5 concurrency throttling, foreground-yield, and aging anti-starvation
- Hard freeze on formal JEPA training/promotion until Gate 4 acceptance
- 8-stage monotonic Trace with session_id/task_id/span_id/parent_span_id/cancel_reason/failure_reason/stage_duration_ms
  and automatic PII/secret/raw-pixel scrubbing.
- Scheduler NEVER bypasses or adapts around Rust Safety Gate.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from enum import IntEnum
import json
from pathlib import Path
import time
from typing import Any, Awaitable, Callable
import uuid

TRACE_STAGES: tuple[str, ...] = (
    "input_received",
    "scheduler_arbitrated",
    "planner_started",
    "skill_or_mcp_checked",
    "action_enqueued",
    "executor_dispatched",
    "verifier_done",
    "task_finished",
)

_SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "credential",
    "jpeg",
    "png",
    "bgra",
    "pixel",
    "image_b64",
    "clipboard",
)


class PriorityClass(IntEnum):
    P0_CANCEL = 0
    P1_USER_NEW = 1
    P2_SAFETY_CONFIRM = 2
    P3_ACTIVE_EXEC = 3
    P4_BG_PLANNING = 4
    P5_LEARNING_INDEX = 5


@dataclass
class TaskEnvelope:
    task_id: str
    trace_id: str
    session_id: str
    revision: int
    priority: PriorityClass
    goal: str
    source: str
    created_monotonic_ms: float = field(default_factory=lambda: time.monotonic() * 1000.0)
    timeout_ms: int = 30_000


@dataclass
class FullTraceSpan:
    trace_id: str
    session_id: str
    task_id: str
    span_id: str
    parent_span_id: str
    revision: int
    action_id: str
    priority: str
    input_state: str
    stage: str
    stage_start_monotonic_ms: float
    stage_end_monotonic_ms: float
    stage_duration_ms: float
    task_elapsed_ms: float
    cancel_reason: str = ""
    failure_reason: str = ""
    error_code: str = ""
    verification_status: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_safe_dict(self) -> dict[str, Any]:
        safe_meta = {
            k: v
            for k, v in self.metadata.items()
            if not any(tok in k.lower() for tok in _SENSITIVE_KEY_TOKENS)
        }
        d = asdict(self)
        d["metadata"] = safe_meta
        return d


class FullTraceRecorder:
    """Append-only NDJSON 8-stage trace writer with 10 MB rotation and automatic PII scrubbing."""

    def __init__(self, trace_path: Path | None = None, *, max_bytes: int = 10 * 1024 * 1024) -> None:
        self.trace_path = trace_path
        self.max_bytes = max(64 * 1024, int(max_bytes))
        self._spans: list[dict[str, Any]] = []

    def record(
        self,
        *,
        trace_id: str,
        session_id: str,
        task_id: str,
        revision: int,
        priority: PriorityClass,
        stage: str,
        stage_start_ms: float,
        stage_end_ms: float | None = None,
        task_start_ms: float | None = None,
        parent_span_id: str = "",
        action_id: str = "",
        input_state: str = "Clean",
        cancel_reason: str = "",
        failure_reason: str = "",
        error_code: str = "",
        verification_status: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        end_ms = time.monotonic() * 1000.0 if stage_end_ms is None else float(stage_end_ms)
        start_ms = float(stage_start_ms)
        t0 = start_ms if task_start_ms is None else float(task_start_ms)
        span = FullTraceSpan(
            trace_id=trace_id,
            session_id=session_id,
            task_id=task_id,
            span_id=f"sp_{uuid.uuid4().hex[:10]}",
            parent_span_id=parent_span_id,
            revision=int(revision),
            action_id=action_id,
            priority=priority.name,
            input_state=input_state,
            stage=stage,
            stage_start_monotonic_ms=round(start_ms, 3),
            stage_end_monotonic_ms=round(end_ms, 3),
            stage_duration_ms=round(max(0.0, end_ms - start_ms), 3),
            task_elapsed_ms=round(max(0.0, end_ms - t0), 3),
            cancel_reason=cancel_reason,
            failure_reason=failure_reason,
            error_code=error_code,
            verification_status=verification_status,
            metadata=dict(metadata or {}),
        )
        safe = span.to_safe_dict()
        self._spans.append(safe)
        if len(self._spans) > 2000:
            self._spans = self._spans[-1000:]
        self._persist(safe)
        return safe

    def _persist(self, payload: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        try:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            if self.trace_path.exists() and self.trace_path.stat().st_size >= self.max_bytes:
                rotated = self.trace_path.with_suffix(".jsonl.1")
                if rotated.exists():
                    rotated.unlink(missing_ok=True)
                self.trace_path.rename(rotated)
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def recent_spans(self, task_id: str | None = None) -> list[dict[str, Any]]:
        if task_id is None:
            return list(self._spans)
        return [s for s in self._spans if s.get("task_id") == task_id]


@dataclass
class _BgJob:
    job_id: str
    priority: PriorityClass
    enqueued_at: float
    fn: Callable[[], Awaitable[Any]]
    is_jepa_training: bool = False
    aging_interval_s: float = 30.0

    def effective_rank(self, now: float) -> float:
        # Lower rank runs earlier; aging slowly improves rank within P4/P5 without ever beating P0-P3
        age_bonus = min(0.95, max(0.0, (now - self.enqueued_at) / max(1.0, self.aging_interval_s)) * 0.25)
        return float(int(self.priority)) - age_bonus


class PriorityScheduler:
    """Unified P0–P5 priority fair scheduler with P0 preemption, revision fencing & P4/P5 aging."""

    def __init__(
        self,
        *,
        session_id: str = "default",
        trace_path: Path | None = None,
        max_bg_concurrency: int = 2,
        jepa_training_frozen: bool = True,
    ) -> None:
        self.session_id = session_id
        self.trace = FullTraceRecorder(trace_path)
        self.max_bg_concurrency = max(1, int(max_bg_concurrency))
        self.jepa_training_frozen = bool(jepa_training_frozen)

        self._revision: int = 0
        self._task_seq: int = 0
        self._foreground_active: bool = False
        self._foreground_idle_since: float = time.monotonic()
        self._cancel_listeners: list[Callable[[str, int], None]] = []
        self._bg_queue: list[_BgJob] = []
        self._bg_running: int = 0

        # Performance telemetry buckets
        self.sched_latencies_ms: list[float] = []
        self.cancel_latencies_ms: list[float] = []
        self.p1_wait_ms: list[float] = []

    @property
    def current_revision(self) -> int:
        return self._revision

    def is_revision_current(self, rev: int) -> bool:
        return rev > 0 and rev == self._revision

    def register_cancel_listener(self, cb: Callable[[str, int], None]) -> None:
        self._cancel_listeners.append(cb)

    def mark_foreground_active(self, active: bool) -> None:
        self._foreground_active = active
        if not active:
            self._foreground_idle_since = time.monotonic()

    def begin_foreground_task(
        self,
        *,
        goal: str,
        source: str,
        priority: PriorityClass = PriorityClass.P1_USER_NEW,
    ) -> TaskEnvelope:
        t0 = time.monotonic() * 1000.0
        self._revision += 1
        self._task_seq += 1
        env = TaskEnvelope(
            task_id=f"task_{self._task_seq}_{uuid.uuid4().hex[:6]}",
            trace_id=f"tr_{uuid.uuid4().hex[:10]}",
            session_id=self.session_id,
            revision=self._revision,
            priority=priority,
            goal=goal,
            source=source,
            created_monotonic_ms=t0,
        )
        self._foreground_active = True
        elapsed = time.monotonic() * 1000.0 - t0
        self.sched_latencies_ms.append(elapsed)
        return env

    def trigger_p0_cancel(self, *, reason: str, task_id: str = "", trace_id: str = "") -> tuple[int, float]:
        """Independent P0 interrupt path: monotonic revision++ & broadcast cancel."""
        t0 = time.monotonic() * 1000.0
        self._revision += 1
        new_rev = self._revision
        for cb in list(self._cancel_listeners):
            try:
                cb(reason, new_rev)
            except Exception:
                pass
        self._foreground_active = False
        self._foreground_idle_since = time.monotonic()
        t1 = time.monotonic() * 1000.0
        cancel_ms = max(0.0, t1 - t0)
        self.cancel_latencies_ms.append(cancel_ms)
        self.trace.record(
            trace_id=trace_id or f"tr_cancel_{new_rev}",
            session_id=self.session_id,
            task_id=task_id or "p0_interrupt",
            revision=new_rev,
            priority=PriorityClass.P0_CANCEL,
            stage="scheduler_arbitrated",
            stage_start_ms=t0,
            stage_end_ms=t1,
            cancel_reason=reason,
            metadata={"decision": "p0_cancel", "new_revision": new_rev},
        )
        return new_rev, cancel_ms

    def arbitrate_incoming(
        self,
        *,
        goal: str,
        source: str,
        active_running: bool,
        is_stop: bool,
        interrupt: bool | None,
        stalled_s: float,
        queue_enabled: bool,
    ) -> str:
        """Return one of: 'cancel', 'supersede', 'queue', 'start'."""
        if is_stop:
            return "cancel"
        if not active_running:
            return "start"
        if interrupt is True or stalled_s >= 22.0:
            return "supersede"
        if queue_enabled:
            return "queue"
        return "supersede"

    def enqueue_background(
        self,
        *,
        job_id: str,
        priority: PriorityClass,
        fn: Callable[[], Awaitable[Any]],
        is_jepa_training: bool = False,
        aging_interval_s: float = 30.0,
    ) -> tuple[bool, str]:
        """Enqueue a P4/P5 background job; hard-blocks formal JEPA training while frozen."""
        if priority < PriorityClass.P4_BG_PLANNING:
            return False, "only_p4_p5_allowed_in_background_queue"
        if is_jepa_training and self.jepa_training_frozen:
            return False, "FROZEN_UNTIL_GATE4"
        self._bg_queue.append(
            _BgJob(
                job_id=job_id,
                priority=priority,
                enqueued_at=time.monotonic(),
                fn=fn,
                is_jepa_training=is_jepa_training,
                aging_interval_s=aging_interval_s,
            )
        )
        return True, "queued"

    async def drain_one_background(self, *, now: float | None = None) -> tuple[str | None, Any]:
        """Run at most one P4/P5 job using aging rank ONLY when foreground is idle."""
        if self._foreground_active or self._bg_running >= self.max_bg_concurrency or not self._bg_queue:
            return None, None
        cur_now = time.monotonic() if now is None else float(now)
        self._bg_queue.sort(key=lambda j: j.effective_rank(cur_now))
        job = self._bg_queue.pop(0)
        self._bg_running += 1
        try:
            res = await job.fn()
            return job.job_id, res
        finally:
            self._bg_running = max(0, self._bg_running - 1)


@dataclass
class TaskCheckpoint:
    """Semantic checkpoint for nested task interruption (never stores raw screen coordinates)."""

    task_id: str
    goal: str
    semantic_anchor: str
    context_version: int
    revision: int
    state: str = "active"  # active | paused | reobserve_required | completed | discarded


class NestedTaskStack:
    """Nested interrupt/resume task stack enforcing Reobserve before parent resumption."""

    def __init__(self) -> None:
        self._frames: list[TaskCheckpoint] = []

    @property
    def depth(self) -> int:
        return len(self._frames)

    def current(self) -> TaskCheckpoint | None:
        return self._frames[-1] if self._frames else None

    def push_task(
        self,
        *,
        task_id: str,
        goal: str,
        semantic_anchor: str,
        context_version: int,
        revision: int,
    ) -> TaskCheckpoint:
        if any(tok in semantic_anchor.lower() for tok in ("x=", "y=", "raw_xy:")):
            raise ValueError("TaskCheckpoint must store semantic anchor, never raw screen coordinates")
        if self._frames:
            self._frames[-1].state = "paused"
        cp = TaskCheckpoint(
            task_id=task_id,
            goal=goal,
            semantic_anchor=semantic_anchor,
            context_version=context_version,
            revision=revision,
            state="active",
        )
        self._frames.append(cp)
        return cp

    def complete_top_subtask(self) -> tuple[TaskCheckpoint | None, TaskCheckpoint | None]:
        """Finish current subtask; parent enters mandatory reobserve_required before resuming."""
        if not self._frames:
            return None, None
        done = self._frames.pop()
        done.state = "completed"
        parent = self._frames[-1] if self._frames else None
        if parent is not None:
            parent.state = "reobserve_required"
        return done, parent

    def confirm_parent_reobserved(self, new_context_version: int) -> TaskCheckpoint:
        if not self._frames:
            raise ValueError("TaskStack is empty")
        top = self._frames[-1]
        if new_context_version <= top.context_version:
            raise ValueError(
                f"Reobserve requires newer context_version ({new_context_version} <= {top.context_version})"
            )
        top.context_version = new_context_version
        top.state = "active"
        return top

    def can_resume_top(self) -> bool:
        return bool(self._frames) and self._frames[-1].state == "active"

    def discard_top(self) -> TaskCheckpoint | None:
        if not self._frames:
            return None
        dropped = self._frames.pop()
        dropped.state = "discarded"
        if self._frames:
            self._frames[-1].state = "reobserve_required"
        return dropped

    def cancel_all(self) -> list[TaskCheckpoint]:
        dropped = list(reversed(self._frames))
        for cp in dropped:
            cp.state = "discarded"
        self._frames.clear()
        return dropped
