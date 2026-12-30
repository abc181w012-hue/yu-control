"""Gate 3 — Agent Orchestration, Immutable Plan-Approval Binding, Strict Schema Validation,
Write-Resource Locking, and Observable Model Routing.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import shutil
import time
import uuid
from typing import Any, AsyncIterator

from .scheduler import FullTraceRecorder, PriorityClass


class TaskState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_ALLOWED_TRANSITIONS: dict[TaskState, set[TaskState]] = {
    TaskState.PENDING: {TaskState.RUNNING, TaskState.WAITING_APPROVAL, TaskState.CANCELLED, TaskState.FAILED},
    TaskState.WAITING_APPROVAL: {TaskState.RUNNING, TaskState.CANCELLED, TaskState.FAILED},
    TaskState.RUNNING: {TaskState.WAITING_APPROVAL, TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED},
    TaskState.COMPLETED: set(),
    TaskState.FAILED: set(),
    TaskState.CANCELLED: set(),
}


class ModelTier(str, Enum):
    LOCAL_RULE = "local_rule"
    FAST_MODEL = "fast_model"
    STRONG_MODEL = "strong_model"


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    action_type: str
    target_resource: str
    params: dict[str, Any] = field(default_factory=dict)
    read_only: bool = False


@dataclass(frozen=True)
class ExecutionPlan:
    """Immutable plan bound to canonical digest, session, target, capabilities, and expiry."""

    plan_id: str
    session_id: str
    target_identity: str
    capability_set: tuple[str, ...]
    risk_level: str  # T0 | T1 | T2 | T3
    steps: tuple[PlanStep, ...]
    created_at_ms: float
    expires_at_ms: float
    policy_version: str = "policy-v1"
    approval_id: str = ""
    plan_digest: str = ""

    @staticmethod
    def compute_digest(
        *,
        plan_id: str,
        session_id: str,
        target_identity: str,
        capability_set: tuple[str, ...],
        risk_level: str,
        steps: tuple[PlanStep, ...],
        policy_version: str,
    ) -> str:
        canonical = {
            "plan_id": plan_id,
            "session_id": session_id,
            "target_identity": target_identity,
            "capability_set": sorted(capability_set),
            "risk_level": risk_level,
            "policy_version": policy_version,
            "steps": [
                {
                    "step_id": s.step_id,
                    "action_type": s.action_type,
                    "target_resource": s.target_resource,
                    "params": s.params,
                    "read_only": s.read_only,
                }
                for s in steps
            ],
        }
        raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def create(
        cls,
        *,
        session_id: str,
        target_identity: str,
        capability_set: tuple[str, ...],
        risk_level: str,
        steps: tuple[PlanStep, ...],
        ttl_ms: float = 60_000.0,
        policy_version: str = "policy-v1",
        approval_id: str = "",
        plan_id: str | None = None,
        now_ms: float | None = None,
    ) -> "ExecutionPlan":
        pid = plan_id or f"plan_{uuid.uuid4().hex[:12]}"
        t0 = (time.monotonic() * 1000.0) if now_ms is None else float(now_ms)
        digest = cls.compute_digest(
            plan_id=pid,
            session_id=session_id,
            target_identity=target_identity,
            capability_set=capability_set,
            risk_level=risk_level,
            steps=steps,
            policy_version=policy_version,
        )
        return cls(
            plan_id=pid,
            session_id=session_id,
            target_identity=target_identity,
            capability_set=tuple(sorted(capability_set)),
            risk_level=risk_level,
            steps=tuple(steps),
            created_at_ms=t0,
            expires_at_ms=t0 + float(ttl_ms),
            policy_version=policy_version,
            approval_id=approval_id,
            plan_digest=digest,
        )


@dataclass(frozen=True)
class ApprovalCheck:
    approved: bool
    reason: str = "ok"


def verify_plan_approval(
    plan: ExecutionPlan,
    *,
    current_session_id: str,
    now_ms: float | None = None,
    expected_digest: str | None = None,
) -> ApprovalCheck:
    """Reject modified plan digest, cross-session replay, expired approval, or missing high-risk approval."""
    now = (time.monotonic() * 1000.0) if now_ms is None else float(now_ms)
    if plan.session_id != current_session_id:
        return ApprovalCheck(False, f"session_mismatch:{plan.session_id}!={current_session_id}")
    if now > plan.expires_at_ms:
        return ApprovalCheck(False, "plan_approval_expired")
    recomputed = ExecutionPlan.compute_digest(
        plan_id=plan.plan_id,
        session_id=plan.session_id,
        target_identity=plan.target_identity,
        capability_set=plan.capability_set,
        risk_level=plan.risk_level,
        steps=plan.steps,
        policy_version=plan.policy_version,
    )
    if recomputed != plan.plan_digest:
        return ApprovalCheck(False, "plan_digest_mismatch_reapproval_required")
    if expected_digest is not None and recomputed != expected_digest:
        return ApprovalCheck(False, "approved_digest_changed_reapproval_required")
    if plan.risk_level.upper() in ("T2", "T3") and not plan.approval_id.strip():
        return ApprovalCheck(False, f"missing_approval_id_for_{plan.risk_level}")
    if plan.risk_level.upper() == "T4":
        return ApprovalCheck(False, "forbidden_risk_level_T4")
    return ApprovalCheck(True, "ok")


_ALLOWED_MODEL_ACTION_KEYS = frozenset({"action", "args", "target", "expected_postcondition", "confidence"})


def _strict_no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key rejected: {k!r}")
        out[k] = v
    return out


def validate_model_action_payload(raw_json: str, *, max_bytes: int = 32_768) -> dict[str, Any]:
    """Strict schema check for untrusted model JSON: rejects oversize, duplicate keys, and unknown fields."""
    raw_bytes = raw_json.encode("utf-8")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Payload exceeds max_bytes ({len(raw_bytes)} > {max_bytes})")
    obj = json.loads(raw_json, object_pairs_hook=_strict_no_duplicate_keys_hook)
    if not isinstance(obj, dict):
        raise ValueError("Model action payload must be a JSON object")
    unknown = set(obj.keys()) - _ALLOWED_MODEL_ACTION_KEYS
    if unknown:
        raise ValueError(f"Unknown fields rejected: {sorted(unknown)}")
    action = obj.get("action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("Field 'action' must be a non-empty string")
    args = obj.get("args", {})
    if not isinstance(args, dict):
        raise ValueError("Field 'args' must be an object")
    if "confidence" in obj and not isinstance(obj["confidence"], (int, float)):
        raise ValueError("Field 'confidence' must be numeric")
    return obj


class ResourceLockManager:
    """Allows concurrent read-only observations while serializing writes per target resource."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, resource_id: str) -> asyncio.Lock:
        lk = self._locks.get(resource_id)
        if lk is None:
            lk = asyncio.Lock()
            self._locks[resource_id] = lk
        return lk

    @asynccontextmanager
    async def acquire(self, resource_id: str, *, read_only: bool = False) -> AsyncIterator[None]:
        if read_only or not resource_id:
            yield
            return
        lk = self._get_lock(resource_id)
        async with lk:
            yield


@dataclass(frozen=True)
class RouteDecision:
    tier: ModelTier
    timeout_ms: int
    reason: str


class ModelRouter:
    """Observable model tier router with explicit timeout budgets."""

    def __init__(self, *, default_budget_ms: int = 15_000) -> None:
        self.default_budget_ms = int(default_budget_ms)

    def route(
        self,
        *,
        task_kind: str,
        complexity: str = "normal",
        remaining_budget_ms: int | None = None,
    ) -> RouteDecision:
        budget = self.default_budget_ms if remaining_budget_ms is None else int(remaining_budget_ms)
        if budget <= 0:
            raise ValueError("Model routing budget exhausted (<= 0 ms)")
        kind = task_kind.strip().lower()
        comp = complexity.strip().lower()
        if kind in ("window_switch", "open_app", "clear_overlay", "local_macro"):
            return RouteDecision(ModelTier.LOCAL_RULE, min(budget, 500), "deterministic_local_rule")
        if comp in ("high", "multi_step_planning", "recovery") and budget >= 4_000:
            return RouteDecision(ModelTier.STRONG_MODEL, min(budget, 12_000), "complex_planning_tier")
        return RouteDecision(ModelTier.FAST_MODEL, min(budget, 4_000), "default_fast_tier")


class TaskOrchestrator:
    """Task state machine + plan approval gate + resource lock + observable model router."""

    def __init__(
        self,
        *,
        session_id: str,
        trace: FullTraceRecorder | None = None,
    ) -> None:
        self.session_id = session_id
        self.trace = trace
        self.locks = ResourceLockManager()
        self.router = ModelRouter()
        self._states: dict[str, TaskState] = {}
        self._approved_digests: dict[str, str] = {}

    def create_task(self, task_id: str) -> TaskState:
        self._states[task_id] = TaskState.PENDING
        return TaskState.PENDING

    def state_of(self, task_id: str) -> TaskState:
        return self._states.get(task_id, TaskState.PENDING)

    def transition(self, task_id: str, new_state: TaskState) -> TaskState:
        cur = self._states.get(task_id, TaskState.PENDING)
        if new_state not in _ALLOWED_TRANSITIONS[cur]:
            raise ValueError(f"Illegal task state transition: {cur.value} -> {new_state.value}")
        self._states[task_id] = new_state
        return new_state

    def register_approved_plan(self, plan: ExecutionPlan, *, now_ms: float | None = None) -> ApprovalCheck:
        chk = verify_plan_approval(plan, current_session_id=self.session_id, now_ms=now_ms)
        if chk.approved:
            self._approved_digests[plan.plan_id] = plan.plan_digest
        return chk

    def authorize_plan_execution(
        self,
        plan: ExecutionPlan,
        *,
        task_id: str = "",
        trace_id: str = "",
        revision: int = 0,
        now_ms: float | None = None,
    ) -> ApprovalCheck:
        t0 = time.monotonic() * 1000.0
        expected = self._approved_digests.get(plan.plan_id)
        chk = verify_plan_approval(
            plan,
            current_session_id=self.session_id,
            now_ms=now_ms,
            expected_digest=expected,
        )
        t1 = time.monotonic() * 1000.0
        if self.trace is not None:
            self.trace.record(
                trace_id=trace_id or f"trace_{plan.plan_id}",
                session_id=self.session_id,
                task_id=task_id or plan.plan_id,
                revision=revision,
                priority=PriorityClass.P2_SAFETY_CONFIRM,
                stage="planner_done",
                stage_start_ms=t0,
                stage_end_ms=t1,
                task_start_ms=t0,
                action_id=plan.plan_id,
                failure_reason="" if chk.approved else chk.reason,
                verification_status="approved" if chk.approved else "rejected",
                metadata={
                    "plan_digest": plan.plan_digest[:16],
                    "risk_level": plan.risk_level,
                    "policy_version": plan.policy_version,
                },
            )
        return chk


@dataclass(frozen=True)
class LocalCliProvider:
    """Discovered local CLI subscription provider (planning only; never bypasses Rust Safety Gate)."""

    name: str
    executable: str
    available: bool
    authority_eligible: bool = False


def discover_local_cli_providers(
    candidates: tuple[str, ...] = ("claude", "codex", "gemini", "opencode"),
    which_fn: Any | None = None,
) -> list[LocalCliProvider]:
    """Read-only discovery of installed local CLI tools for optional BYOS planning."""
    resolver = which_fn or shutil.which
    found: list[LocalCliProvider] = []
    for name in candidates:
        path = resolver(name)
        found.append(
            LocalCliProvider(
                name=name,
                executable=str(path or ""),
                available=bool(path),
                authority_eligible=False,
            )
        )
    return found


@dataclass(frozen=True)
class LiveContextSnapshot:
    """Structured Live Context snapshot with TTL, window/display topology, and privacy metadata."""

    context_version: int
    foreground_hwnd: int
    app_id: str
    display_id: str
    dpi_scale: float
    frame_id: str
    created_at_ms: float
    ttl_ms: float = 5_000.0
    uia_summary: tuple[str, ...] = ()
    recent_events: tuple[str, ...] = ()
    privacy_redacted: bool = True

    def is_valid_for(
        self,
        *,
        now_ms: float,
        current_hwnd: int,
        current_display_id: str,
        current_dpi_scale: float,
    ) -> tuple[bool, str]:
        if (now_ms - self.created_at_ms) > self.ttl_ms:
            return False, "context_ttl_expired"
        if current_hwnd and self.foreground_hwnd and current_hwnd != self.foreground_hwnd:
            return False, "foreground_hwnd_changed"
        if current_display_id and self.display_id and current_display_id != self.display_id:
            return False, "display_topology_changed"
        if abs(current_dpi_scale - self.dpi_scale) > 1e-3:
            return False, "dpi_scale_changed"
        return True, "ok"


@dataclass(frozen=True)
class DelegatedBackgroundBrief:
    """Compact structured handoff from fast Live Context frontend to async backend orchestrator."""

    brief_id: str
    goal: str
    context_version: int
    app_id: str
    key_facts: tuple[str, ...]
    requires_desktop_focus: bool = False


class AsyncLiveContextDelegator:
    """Two-tier Live Context delegator: compresses multi-frame context and dispatches async tasks without stealing focus."""

    def __init__(self, orchestrator: TaskOrchestrator) -> None:
        self.orchestrator = orchestrator
        self._queue: list[DelegatedBackgroundBrief] = []

    def compress_and_delegate(
        self,
        *,
        brief_id: str,
        goal: str,
        snapshot: LiveContextSnapshot,
        spoken_clauses: list[str],
    ) -> DelegatedBackgroundBrief:
        facts = tuple(
            [f"app={snapshot.app_id}", f"frame={snapshot.frame_id}"]
            + [c.strip() for c in spoken_clauses if c.strip()][:8]
        )
        brief = DelegatedBackgroundBrief(
            brief_id=brief_id,
            goal=goal.strip(),
            context_version=snapshot.context_version,
            app_id=snapshot.app_id,
            key_facts=facts,
            requires_desktop_focus=False,
        )
        self.orchestrator.create_task(brief_id)
        self._queue.append(brief)
        return brief

    def pending_briefs(self) -> list[DelegatedBackgroundBrief]:
        return list(self._queue)
