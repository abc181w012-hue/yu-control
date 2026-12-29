"""Unified Rust/Python execution contract for yu-control (LL-0.9 Phase 5 P1).

Establishes a single cross-language JSON schema shared between Python planners/skills
and the authoritative Rust executor & safety controller:
- TaskState
- ActionEnvelope (with schema validation, revision, risk & approval_token)
- VerificationResult (`Verified / SentNotVerified / Failed / Unknown`)
- CancellationSemantics
- RetryPolicy
- ErrorCode taxonomy
- TraceEvent (monotonic timing schema, zero raw screen pixels/secrets)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

CONTRACT_VERSION = "ll-0.9-v1"


class TaskState(str, Enum):
    IDLE = "Idle"
    LISTENING = "Listening"
    INTERPRETING = "Interpreting"
    EXECUTING = "Executing"
    VERIFYING = "Verifying"
    RESPONDING = "Responding"
    PAUSED = "Paused"
    NEEDS_APPROVAL = "NeedsApproval"
    RECOVERING = "Recovering"
    CANCELLED = "Cancelled"
    FAILED = "Failed"


class ActionSource(str, Enum):
    LOCAL = "local"
    SKILL = "skill"
    PLANNER = "planner"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class VerificationStatus(str, Enum):
    VERIFIED = "Verified"
    SENT_NOT_VERIFIED = "SentNotVerified"
    FAILED = "Failed"
    UNKNOWN = "Unknown"


class ErrorCode(str, Enum):
    NETWORK_TRANSIENT = "NetworkTransient"
    MODEL_TIMEOUT = "ModelTimeout"
    SAFETY_BLOCKED = "SafetyBlocked"
    REVISION_STALE = "RevisionStale"
    PRECONDITION_FAILED = "PreconditionFailed"
    VERIFICATION_FAILED = "VerificationFailed"
    EXECUTION_FAILED = "ExecutionFailed"
    UNKNOWN_INPUT_STATE = "UnknownInputState"


@dataclass
class ActionEnvelope:
    """Authoritative action envelope validated and executed solely by Rust."""

    action_id: str
    task_id: str
    revision: int
    kind: str
    target: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    precondition: dict[str, Any] = field(default_factory=dict)
    postcondition: dict[str, Any] = field(default_factory=dict)
    risk: str = RiskLevel.LOW.value
    timeout_ms: int = 5000
    idempotency_key: str = ""
    depends_on: list[str] = field(default_factory=list)
    source: str = ActionSource.PLANNER.value
    approval_token: str | None = None
    contract_version: str = CONTRACT_VERSION

    def validate(self) -> tuple[bool, str]:
        if not self.action_id.strip():
            return False, "missing action_id"
        if not self.task_id.strip():
            return False, "missing task_id"
        if self.revision <= 0:
            return False, "revision must be positive"
        if not self.kind.strip():
            return False, "missing kind"
        if self.risk not in {r.value for r in RiskLevel}:
            return False, f"invalid risk: {self.risk}"
        if self.source not in {s.value for s in ActionSource}:
            return False, f"invalid source: {self.source}"
        if self.risk == RiskLevel.HIGH.value and not (self.approval_token or "").strip():
            return False, "high-risk action requires approval_token"
        if self.timeout_ms <= 0:
            return False, "timeout_ms must be positive"
        return True, "ok"

    def to_wire_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_wire_dict(cls, data: dict[str, Any]) -> "ActionEnvelope":
        return cls(
            action_id=str(data.get("action_id") or ""),
            task_id=str(data.get("task_id") or ""),
            revision=int(data.get("revision") or 0),
            kind=str(data.get("kind") or ""),
            target=str(data.get("target") or ""),
            parameters=dict(data.get("parameters") or {}),
            precondition=dict(data.get("precondition") or {}),
            postcondition=dict(data.get("postcondition") or {}),
            risk=str(data.get("risk") or RiskLevel.LOW.value),
            timeout_ms=int(data.get("timeout_ms") or 5000),
            idempotency_key=str(data.get("idempotency_key") or ""),
            depends_on=[str(x) for x in (data.get("depends_on") or [])],
            source=str(data.get("source") or ActionSource.PLANNER.value),
            approval_token=(str(data["approval_token"]) if data.get("approval_token") else None),
            contract_version=str(data.get("contract_version") or CONTRACT_VERSION),
        )


@dataclass(frozen=True)
class ContractVerificationResult:
    status: str
    detail: str
    elapsed_ms: float = 0.0
    error_code: str | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CancellationSemantics:
    reason: str
    superseded_revision: int
    new_revision: int
    release_modifiers: bool = True
    drop_stale_queue: bool = True

    def to_wire_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2
    backoff_ms: int = 150
    retryable_errors: tuple[str, ...] = (
        ErrorCode.NETWORK_TRANSIENT.value,
        ErrorCode.MODEL_TIMEOUT.value,
    )

    def should_retry(self, error_code: str, attempt: int) -> bool:
        return attempt < self.max_retries and error_code in self.retryable_errors


@dataclass(frozen=True)
class TraceEvent:
    """Unified monotonic trace schema; never embeds raw screen pixels or secrets."""

    trace_id: str
    task_id: str
    revision: int
    stage: str
    elapsed_ms: float
    route: str = ""
    verification_status: str | None = None
    error_code: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_wire_dict(self) -> dict[str, Any]:
        # Strip any accidental sensitive keys before serialization
        safe_meta = {
            k: v
            for k, v in self.metadata.items()
            if not any(bad in k.lower() for bad in ("jpeg", "image", "pixel", "secret", "token", "password"))
        }
        out = asdict(self)
        out["metadata"] = safe_meta
        return out
