"""Gate 6 — Declarative Skills Runtime (Manifest, Least-Privilege, Promotion & Rollback)
and Layered Memory Store (Working / Episodic / Semantic / Procedural with TTL & Forget).

Hard invariants:
- Skills NEVER receive default generic shell / file_write / desktop_input privileges.
- Skill upgrades that expand `required_capabilities` cannot auto-promote; they require fresh human approval.
- Memory records carry `authority_eligible = False` permanently and can NEVER serve as permission grants.
- Episodic memory requires explicit user consent and automatically scrubs sensitive fields.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import time
import uuid
from typing import Any

from .data_governance import DEFAULT_SENSITIVE_KEYWORDS, scrub_sensitive_fields


class SkillStage(str, Enum):
    DRAFT = "draft"
    STATIC_VALIDATED = "static_validated"
    SANDBOX_TESTED = "sandbox_tested"
    APPROVED = "approved"
    CANARY = "canary"
    STABLE = "stable"


_FORBIDDEN_DEFAULT_CAPABILITIES = frozenset({
    "shell",
    "shell.exec",
    "file_write",
    "fs.write_all",
    "desktop_input",
    "win32.send_input",
})


@dataclass(frozen=True)
class SkillManifest:
    name: str
    version: str
    description: str
    required_capabilities: tuple[str, ...]
    risk_level: str = "T1"
    allowed_targets: tuple[str, ...] = ()
    timeout_ms: int = 5_000
    provenance: str = ""
    signature: str = ""
    stage: SkillStage = SkillStage.DRAFT
    approval_id: str = ""


class SkillRegistry:
    """Versioned skill registry with static validation, anti-privilege-escalation, and rollback."""

    def __init__(self) -> None:
        self._versions: dict[str, dict[str, SkillManifest]] = {}
        self._active_stable: dict[str, str] = {}
        self._previous_stable: dict[str, str] = {}

    def validate_manifest(self, manifest: SkillManifest) -> tuple[bool, str]:
        if not manifest.name.strip() or not manifest.version.strip():
            return (False, "missing_name_or_version")
        forbidden = [c for c in manifest.required_capabilities if c.strip().lower() in _FORBIDDEN_DEFAULT_CAPABILITIES]
        if forbidden:
            return (False, f"forbidden_default_capabilities:{','.join(sorted(forbidden))}")
        if manifest.risk_level.upper() == "T4":
            return (False, "forbidden_risk_level_T4")
        return (True, "ok")

    def register_skill(self, manifest: SkillManifest) -> tuple[bool, str]:
        ok, reason = self.validate_manifest(manifest)
        if not ok:
            return (False, reason)
        # Check capability expansion against currently active stable version
        active_ver = self._active_stable.get(manifest.name)
        stored = manifest
        if active_ver is not None:
            prev = self._versions[manifest.name][active_ver]
            expanded = set(manifest.required_capabilities) - set(prev.required_capabilities)
            if expanded and not manifest.approval_id.strip():
                # Downgrade to DRAFT and reject auto-elevation
                stored = replace(manifest, stage=SkillStage.DRAFT)
                self._versions.setdefault(manifest.name, {})[stored.version] = stored
                return (False, f"capability_expansion_requires_reapproval:{','.join(sorted(expanded))}")
        self._versions.setdefault(manifest.name, {})[stored.version] = stored
        return (True, "registered")

    def promote_to_stable(self, name: str, version: str, *, approval_id: str) -> tuple[bool, str]:
        vers = self._versions.get(name, {})
        if version not in vers:
            return (False, "skill_version_not_found")
        m = vers[version]
        if not m.provenance.strip() or not m.signature.strip():
            return (False, "missing_provenance_or_signature")
        if not approval_id.strip():
            return (False, "human_approval_required")
        prev_active = self._active_stable.get(name)
        if prev_active is not None and prev_active != version:
            prev_m = vers[prev_active]
            expanded = set(m.required_capabilities) - set(prev_m.required_capabilities)
            if expanded and approval_id == prev_m.approval_id:
                return (False, f"capability_expansion_requires_new_approval:{','.join(sorted(expanded))}")
            self._previous_stable[name] = prev_active
        promoted = replace(m, stage=SkillStage.STABLE, approval_id=approval_id)
        vers[version] = promoted
        self._active_stable[name] = version
        return (True, "promoted_to_stable")

    def rollback(self, name: str) -> tuple[bool, str]:
        prev = self._previous_stable.get(name)
        if not prev or prev not in self._versions.get(name, {}):
            return (False, "no_previous_stable_version")
        self._active_stable[name] = prev
        return (True, f"rolled_back_to:{prev}")

    def active_skill(self, name: str) -> SkillManifest | None:
        ver = self._active_stable.get(name)
        if not ver:
            return None
        return self._versions.get(name, {}).get(ver)


class MemoryLayer(str, Enum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    layer: MemoryLayer
    content: dict[str, Any]
    source: str
    confidence: float
    app_scope: str
    created_at_s: float
    ttl_s: float
    authority_eligible: bool = field(default=False, init=False)


class LayeredMemoryStore:
    """Four-layer memory with consent enforcement, sensitive scrubbing, TTL expiry, and forget API."""

    def __init__(self) -> None:
        self._records: dict[str, MemoryRecord] = {}

    def put(
        self,
        *,
        layer: MemoryLayer,
        content: dict[str, Any],
        source: str,
        app_scope: str = "*",
        confidence: float = 0.8,
        ttl_s: float = 3600.0,
        user_consented: bool = False,
        now_s: float | None = None,
    ) -> MemoryRecord:
        if layer == MemoryLayer.EPISODIC and not user_consented:
            raise PermissionError("Episodic memory storage requires explicit user consent.")
        scrubbed = scrub_sensitive_fields(content)
        serialized_low = str(scrubbed).lower()
        if layer == MemoryLayer.EPISODIC:
            for kw in DEFAULT_SENSITIVE_KEYWORDS:
                if kw.lower() in serialized_low:
                    raise PermissionError(f"Sensitive keyword rejected from episodic memory: {kw!r}")
        ts = time.time() if now_s is None else float(now_s)
        rec = MemoryRecord(
            memory_id=f"mem_{uuid.uuid4().hex[:10]}",
            layer=layer,
            content=scrubbed,
            source=source,
            confidence=float(confidence),
            app_scope=app_scope,
            created_at_s=ts,
            ttl_s=float(ttl_s),
        )
        self._records[rec.memory_id] = rec
        return rec

    def purge_expired(self, *, now_s: float | None = None) -> int:
        now = time.time() if now_s is None else float(now_s)
        expired_ids = [
            mid for mid, r in self._records.items() if r.ttl_s > 0 and (now - r.created_at_s) > r.ttl_s
        ]
        for mid in expired_ids:
            self._records.pop(mid, None)
        return len(expired_ids)

    def retrieve(
        self,
        *,
        layer: MemoryLayer | None = None,
        app_scope: str | None = None,
        now_s: float | None = None,
    ) -> list[MemoryRecord]:
        self.purge_expired(now_s=now_s)
        out: list[MemoryRecord] = []
        for rec in self._records.values():
            if layer is not None and rec.layer != layer:
                continue
            if app_scope is not None and rec.app_scope not in ("*", app_scope):
                continue
            out.append(rec)
        return out

    def forget(self, memory_id: str) -> bool:
        return self._records.pop(memory_id, None) is not None

    def clear_working(self) -> int:
        ids = [mid for mid, r in self._records.items() if r.layer == MemoryLayer.WORKING]
        for mid in ids:
            self._records.pop(mid, None)
        return len(ids)
