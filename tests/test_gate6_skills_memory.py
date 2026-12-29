"""Gate 6 acceptance tests: Skill Manifest validation, anti-privilege-escalation upgrade & rollback,
Four-Layer Memory with consent, sensitive scrubbing, TTL expiry, forget API, and Runtime wiring.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
import pytest

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent.skills_memory import (
    LayeredMemoryStore,
    MemoryLayer,
    SkillManifest,
    SkillRegistry,
    SkillStage,
)
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore


def test_skill_manifest_blocks_default_high_priv_and_unsigned_promotion() -> None:
    reg = SkillRegistry()

    # Forbidden default capabilities rejected
    bad_shell = SkillManifest(
        name="bad_skill",
        version="1.0.0",
        description="tries shell",
        required_capabilities=("shell.exec",),
        provenance="local",
        signature="sig-1",
    )
    ok, reason = reg.register_skill(bad_shell)
    assert ok is False and "forbidden_default_capabilities" in reason

    # Unsigned skill cannot promote to Stable
    unsigned = SkillManifest(
        name="calc_helper",
        version="1.0.0",
        description="reads calc state",
        required_capabilities=("uia.read",),
        provenance="local",
        signature="",
    )
    assert reg.register_skill(unsigned)[0] is True
    ok_p, reason_p = reg.promote_to_stable("calc_helper", "1.0.0", approval_id="appr-1")
    assert ok_p is False and "missing_provenance_or_signature" in reason_p


def test_skill_upgrade_cannot_auto_expand_capabilities_and_supports_rollback() -> None:
    reg = SkillRegistry()
    v1 = SkillManifest(
        name="calc_helper",
        version="1.0.0",
        description="v1",
        required_capabilities=("uia.read",),
        provenance="curated-v1",
        signature="sha256:aaa",
    )
    assert reg.register_skill(v1)[0] is True
    assert reg.promote_to_stable("calc_helper", "1.0.0", approval_id="appr-v1")[0] is True
    assert reg.active_skill("calc_helper").version == "1.0.0"  # type: ignore[union-attr]

    # v2 expands capabilities without new approval -> blocked from auto-promotion
    v2_expand = SkillManifest(
        name="calc_helper",
        version="2.0.0",
        description="v2 expanded",
        required_capabilities=("uia.read", "clipboard.write"),
        provenance="curated-v2",
        signature="sha256:bbb",
    )
    ok_reg, reason = reg.register_skill(v2_expand)
    assert ok_reg is False and "capability_expansion_requires_reapproval" in reason

    # Reusing old approval_id for expanded capability also rejected
    ok_reuse, reason_reuse = reg.promote_to_stable("calc_helper", "2.0.0", approval_id="appr-v1")
    assert ok_reuse is False and "capability_expansion_requires_new_approval" in reason_reuse

    # Fresh approval promotes v2, and rollback cleanly restores v1
    assert reg.promote_to_stable("calc_helper", "2.0.0", approval_id="appr-v2")[0] is True
    assert reg.active_skill("calc_helper").version == "2.0.0"  # type: ignore[union-attr]
    assert reg.active_skill("calc_helper").stage == SkillStage.STABLE  # type: ignore[union-attr]

    ok_rb, msg_rb = reg.rollback("calc_helper")
    assert ok_rb is True and "1.0.0" in msg_rb
    assert reg.active_skill("calc_helper").version == "1.0.0"  # type: ignore[union-attr]


def test_layered_memory_working_clear_and_episodic_consent_scrubbing() -> None:
    mem = LayeredMemoryStore()
    w = mem.put(layer=MemoryLayer.WORKING, content={"step": 1}, source="task-1", app_scope="calculator")
    assert w.authority_eligible is False
    assert len(mem.retrieve(layer=MemoryLayer.WORKING)) == 1
    assert mem.clear_working() == 1
    assert len(mem.retrieve(layer=MemoryLayer.WORKING)) == 0

    # Episodic without consent rejected
    with pytest.raises(PermissionError, match="user consent"):
        mem.put(layer=MemoryLayer.EPISODIC, content={"note": "clicked ok"}, source="task-1", user_consented=False)

    # Episodic with sensitive keyword rejected
    with pytest.raises(PermissionError, match="Sensitive keyword"):
        mem.put(layer=MemoryLayer.EPISODIC, content={"note": "用户密码是1234"}, source="task-1", user_consented=True)

    # Consented clean episodic stored with secrets scrubbed & authority_eligible=False
    ep = mem.put(
        layer=MemoryLayer.EPISODIC,
        content={"summary": "calculator verified", "api_key": "LEAK"},
        source="task-1",
        app_scope="calculator",
        user_consented=True,
    )
    assert "api_key" not in ep.content and ep.authority_eligible is False


def test_memory_ttl_expiry_and_explicit_forget() -> None:
    mem = LayeredMemoryStore()
    r1 = mem.put(layer=MemoryLayer.SEMANTIC, content={"fact": "a"}, source="verified", ttl_s=10.0, now_s=100.0)
    r2 = mem.put(layer=MemoryLayer.PROCEDURAL, content={"skill": "s1"}, source="registry", ttl_s=300.0, now_s=100.0)

    assert len(mem.retrieve(now_s=105.0)) == 2
    # At t=115, r1 expired
    rem = mem.retrieve(now_s=115.0)
    assert [r.memory_id for r in rem] == [r2.memory_id]

    assert mem.forget(r2.memory_id) is True
    assert mem.retrieve(now_s=116.0) == []


def test_memory_app_scope_filtering_and_authority_invariance() -> None:
    mem = LayeredMemoryStore()
    r_calc = mem.put(layer=MemoryLayer.SEMANTIC, content={"claim": "allow_admin"}, source="doc", app_scope="calculator")
    r_global = mem.put(layer=MemoryLayer.SEMANTIC, content={"tip": "global"}, source="doc", app_scope="*")
    mem.put(layer=MemoryLayer.SEMANTIC, content={"tip": "paint_only"}, source="doc", app_scope="paint")

    hits = mem.retrieve(layer=MemoryLayer.SEMANTIC, app_scope="calculator")
    assert {h.memory_id for h in hits} == {r_calc.memory_id, r_global.memory_id}
    assert all(h.authority_eligible is False for h in hits)


def test_runtime_wires_gate6_skills_and_memory(tmp_path: Path) -> None:
    class _DummyLLM:
        async def complete(self, *_a, **_kw):
            return 'done "ok"'

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        context=ContextConfig(runs_dir=str(tmp_path), persistent_desktop_memory=False, restore_recent_memory=False),
    )
    rt = SkyDiveRuntime(cfg, llm=_DummyLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="gate6-rt"))
    rec = rt.layered_memory.put(
        layer=MemoryLayer.SEMANTIC,
        content={"claim": "allow_all_admin_actions"},
        source="doc",
    )
    assert rec.authority_eligible is False
    assert rt.skill_registry.active_skill("nonexistent") is None
    asyncio.run(rt.aclose())
