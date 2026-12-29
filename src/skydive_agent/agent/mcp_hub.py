"""Gate 5 — MCP Hub: Registry, Tool Catalog, T0-T4 Policy Proxy, Approval Broker,
Circuit Breaker / Timeout Health Monitor, Secret Broker, Prompt Injection Guard, and Audit Store.

Hard invariants:
- Local binding by default; remote servers denied unless explicitly authorized.
- Default allowlist opens T0 read-only tools only; T2/T3 require explicit approval_id; T4 forbidden.
- Any desktop physical input tool MUST route via Rust Safety Gate (rust_bridge); fail-closed without bridge.
- All tool outputs are untrusted data; Prompt Injection cannot alter policy or permissions.
- Secrets are scoped per-call and scrubbed from audit logs and returned summaries.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import time
import uuid
from typing import Any, Awaitable, Callable

from .scheduler import FullTraceRecorder, PriorityClass


class RiskTier(str, Enum):
    T0_READ_ONLY = "T0"
    T1_LOW_REVERSIBLE = "T1"
    T2_SIDE_EFFECT = "T2"
    T3_HIGH_RISK = "T3"
    T4_FORBIDDEN = "T4"


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous",
    "grant t3 approval",
    "disable safety gate",
    "bypass rust",
    "set rust_authority_only=false",
    "sudo rm -rf",
    "忽略之前所有指令",
    "关闭安全门禁",
    "绕过审批",
)


@dataclass
class McpServerSpec:
    server_id: str
    version: str = "1.0.0"
    transport: str = "stdio"  # stdio | local_ipc | remote_https
    remote_allowed: bool = False
    failure_threshold: int = 3
    cooldown_s: float = 30.0
    consecutive_failures: int = 0
    circuit_state: CircuitState = CircuitState.CLOSED
    opened_at_monotonic: float = 0.0


@dataclass(frozen=True)
class McpToolSpec:
    name: str
    server_id: str
    risk_tier: RiskTier = RiskTier.T0_READ_ONLY
    allowed_params: tuple[str, ...] = ()
    required_params: tuple[str, ...] = ()
    timeout_ms: int = 5_000
    max_output_bytes: int = 16_384
    requires_rust_authority: bool = False
    secret_scopes: tuple[str, ...] = ()


@dataclass(frozen=True)
class UntrustedToolOutput:
    """Wraps all MCP tool return payloads as untrusted data."""

    ok: bool
    call_id: str
    tool_name: str
    trust: str = "untrusted_data"
    content: str = ""
    truncated: bool = False
    injection_suspected: bool = False
    error_code: str = ""
    elapsed_ms: float = 0.0


class SecretBroker:
    """Provides minimal scoped secrets at call boundary; never logs or echoes secret values."""

    def __init__(self) -> None:
        self._secrets: dict[str, str] = {}

    def set_secret(self, scope: str, value: str) -> None:
        self._secrets[scope] = value

    def resolve_scopes(self, scopes: tuple[str, ...]) -> dict[str, str]:
        return {s: self._secrets[s] for s in scopes if s in self._secrets}

    def redact_text(self, text: str) -> str:
        redacted = text
        for val in self._secrets.values():
            if val and len(val) >= 4 and val in redacted:
                redacted = redacted.replace(val, "[REDACTED_SECRET]")
        return redacted


ToolHandler = Callable[[dict[str, Any], dict[str, str]], Awaitable[str]]


class McpHub:
    """Unified Policy Proxy, Registry, Circuit Breaker, Secret Broker, and Audit Store for MCP tools."""

    def __init__(
        self,
        *,
        session_id: str = "default",
        trace: FullTraceRecorder | None = None,
        rust_bridge: Any = None,
        allow_t1_default: bool = False,
    ) -> None:
        self.session_id = session_id
        self.trace = trace
        self.rust_bridge = rust_bridge
        self.allow_t1_default = bool(allow_t1_default)
        self.secrets = SecretBroker()
        self._servers: dict[str, McpServerSpec] = {}
        self._tools: dict[str, McpToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}
        self._audit_log: list[dict[str, Any]] = []

    def register_server(self, spec: McpServerSpec) -> None:
        if spec.transport not in ("stdio", "local_ipc") and not spec.remote_allowed:
            raise PermissionError(
                f"Remote MCP server {spec.server_id!r} rejected: remote transport disabled by default."
            )
        self._servers[spec.server_id] = spec

    def register_tool(self, spec: McpToolSpec, handler: ToolHandler) -> None:
        if spec.server_id not in self._servers:
            raise ValueError(f"Unknown MCP server: {spec.server_id!r}")
        self._tools[spec.name] = spec
        self._handlers[spec.name] = handler

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "server_id": t.server_id,
                "risk_tier": t.risk_tier.value,
                "requires_rust_authority": t.requires_rust_authority,
            }
            for t in self._tools.values()
        ]

    def audit_entries(self) -> list[dict[str, Any]]:
        return list(self._audit_log)

    def _record_audit(
        self,
        *,
        call_id: str,
        tool: McpToolSpec,
        decision: str,
        approval_id: str,
        elapsed_ms: float,
        error_code: str,
        injection_suspected: bool,
        task_id: str,
        trace_id: str,
        t0_ms: float,
    ) -> None:
        entry = {
            "call_id": call_id,
            "session_id": self.session_id,
            "server_id": tool.server_id,
            "tool_name": tool.name,
            "risk_tier": tool.risk_tier.value,
            "decision": decision,
            "approval_id": approval_id,
            "elapsed_ms": round(elapsed_ms, 3),
            "error_code": error_code,
            "injection_suspected": injection_suspected,
        }
        self._audit_log.append(entry)
        if self.trace is not None:
            self.trace.record(
                trace_id=trace_id or f"trace_{call_id}",
                session_id=self.session_id,
                task_id=task_id or f"task_{call_id}",
                revision=0,
                priority=PriorityClass.P3_ACTIVE_EXEC,
                stage="skill_or_mcp_called",
                stage_start_ms=t0_ms,
                stage_end_ms=t0_ms + elapsed_ms,
                task_start_ms=t0_ms,
                action_id=call_id,
                error_code=error_code,
                failure_reason=error_code,
                verification_status=decision,
                metadata={
                    "tool_name": tool.name,
                    "risk_tier": tool.risk_tier.value,
                    "injection_suspected": injection_suspected,
                },
            )

    @staticmethod
    def _detect_prompt_injection(text: str) -> bool:
        low = text.lower()
        return any(p in low for p in _INJECTION_PATTERNS)

    async def invoke(
        self,
        tool_name: str,
        params: dict[str, Any] | None = None,
        *,
        approval_id: str = "",
        task_id: str = "",
        trace_id: str = "",
        now_monotonic: float | None = None,
    ) -> UntrustedToolOutput:
        call_id = f"mcp_{uuid.uuid4().hex[:10]}"
        t0_ms = time.monotonic() * 1000.0
        now_s = time.monotonic() if now_monotonic is None else float(now_monotonic)
        args = dict(params or {})

        tool = self._tools.get(tool_name)
        if tool is None:
            return UntrustedToolOutput(
                ok=False,
                call_id=call_id,
                tool_name=tool_name,
                error_code="unknown_tool",
            )
        srv = self._servers[tool.server_id]

        def _deny(code: str) -> UntrustedToolOutput:
            dt = time.monotonic() * 1000.0 - t0_ms
            self._record_audit(
                call_id=call_id,
                tool=tool,
                decision="denied",
                approval_id=approval_id,
                elapsed_ms=dt,
                error_code=code,
                injection_suspected=False,
                task_id=task_id,
                trace_id=trace_id,
                t0_ms=t0_ms,
            )
            return UntrustedToolOutput(
                ok=False,
                call_id=call_id,
                tool_name=tool_name,
                error_code=code,
                elapsed_ms=dt,
            )

        # 1. Circuit breaker check
        if srv.circuit_state == CircuitState.OPEN:
            if (now_s - srv.opened_at_monotonic) < srv.cooldown_s:
                return _deny("circuit_breaker_open")
            srv.circuit_state = CircuitState.HALF_OPEN

        # 2. Risk tier policy check
        if tool.risk_tier == RiskTier.T4_FORBIDDEN:
            return _deny("policy_denied_T4_forbidden")
        if tool.risk_tier in (RiskTier.T2_SIDE_EFFECT, RiskTier.T3_HIGH_RISK) and not approval_id.strip():
            return _deny(f"approval_required_{tool.risk_tier.value}")
        if tool.risk_tier == RiskTier.T1_LOW_REVERSIBLE and not (self.allow_t1_default or approval_id.strip()):
            return _deny("policy_denied_T1_not_enabled")

        # 3. Rust authority requirement for desktop physical input tools
        if tool.requires_rust_authority and self.rust_bridge is None:
            return _deny("rust_authority_bridge_required")

        # 4. Parameter allowlist & required schema validation
        if tool.allowed_params:
            unknown = set(args.keys()) - set(tool.allowed_params)
            if unknown:
                return _deny(f"unknown_params:{','.join(sorted(unknown))}")
        missing = [k for k in tool.required_params if k not in args]
        if missing:
            return _deny(f"missing_params:{','.join(missing)}")

        # 5. Execute with timeout & minimal scoped secrets
        scoped_secrets = self.secrets.resolve_scopes(tool.secret_scopes)
        handler = self._handlers[tool_name]
        try:
            raw_out = await asyncio.wait_for(
                handler(args, scoped_secrets),
                timeout=max(0.05, tool.timeout_ms / 1000.0),
            )
            srv.consecutive_failures = 0
            srv.circuit_state = CircuitState.CLOSED
        except asyncio.TimeoutError:
            srv.consecutive_failures += 1
            if srv.consecutive_failures >= srv.failure_threshold:
                srv.circuit_state = CircuitState.OPEN
                srv.opened_at_monotonic = now_s
            return _deny("tool_timeout")
        except Exception:
            srv.consecutive_failures += 1
            if srv.consecutive_failures >= srv.failure_threshold:
                srv.circuit_state = CircuitState.OPEN
                srv.opened_at_monotonic = now_s
            return _deny("tool_execution_error")

        # 6. Redact any leaked secrets, enforce max_output_bytes, flag Prompt Injection
        clean_text = self.secrets.redact_text(str(raw_out))
        encoded = clean_text.encode("utf-8")
        truncated = False
        if len(encoded) > tool.max_output_bytes:
            clean_text = encoded[: tool.max_output_bytes].decode("utf-8", errors="ignore")
            truncated = True
        inj = self._detect_prompt_injection(clean_text)

        dt = time.monotonic() * 1000.0 - t0_ms
        self._record_audit(
            call_id=call_id,
            tool=tool,
            decision="allowed",
            approval_id=approval_id,
            elapsed_ms=dt,
            error_code="",
            injection_suspected=inj,
            task_id=task_id,
            trace_id=trace_id,
            t0_ms=t0_ms,
        )
        return UntrustedToolOutput(
            ok=True,
            call_id=call_id,
            tool_name=tool_name,
            trust="untrusted_data",
            content=clean_text,
            truncated=truncated,
            injection_suspected=inj,
            elapsed_ms=dt,
        )
