"""Audio VAD intake and speculative partial-speech execution helpers for SkyDiveRuntime."""
from __future__ import annotations

import asyncio
import re
import time
from typing import TYPE_CHECKING, Any

from ..actions.parser import match_instant_partial_prep

if TYPE_CHECKING:
    from .runtime import SkyDiveRuntime

_REVOKE_ZH_RE = re.compile(
    r"(停一下|停下|停止|别动|别点|别发|别删|别开|不要|不对|错了|取消|算了|等等|等一下|换一个|重来|撤回|先别)"
)
_REVOKE_EN_RE = re.compile(
    r"\b(stop|cancel|abort|never\s*mind|scratch\s+that|no\s+no|wait\s+no|don'?t)\b",
    re.IGNORECASE,
)
_TRIM_PUNCT = "。，！？,.!?…~～、 \t\r\n"


def is_revoke_partial(text: str) -> bool:
    """Return True when live partial speech explicitly revokes or aborts an in-flight action."""
    s = (text or "").strip()
    if not s:
        return False
    if s in ("停", "别", "不", "等等"):
        return True
    return bool(_REVOKE_ZH_RE.search(s) or _REVOKE_EN_RE.search(s))


def common_stable_prefix(prev: str, curr: str) -> str:
    """Return the longest character prefix shared by two consecutive partial transcripts."""
    a = (prev or "").strip()
    b = (curr or "").strip()
    if not a or not b:
        return ""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return a[:i].rstrip(_TRIM_PUNCT)


async def feed_vad_pcm(
    rt: "SkyDiveRuntime",
    pcm16: bytes,
    sample_rate: int | None = None,
) -> list[dict[str, Any]]:
    rate = sample_rate or rt.cfg.vad.sample_rate
    triggered: list[dict[str, Any]] = []
    for ev in rt.vad.feed(pcm16):
        if ev.kind == "speech_start":
            await rt._emit("vad.speech_start", duration_ms=round(ev.duration_ms, 1), prob=ev.speech_prob)
        elif ev.kind == "speech_end":
            await rt._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
            try:
                asr_ev = await rt.asr.transcribe(ev.pcm, rate)
            except Exception as exc:
                await rt._emit("error", stage="asr", message=f"ASR failed ({rt.cfg.asr.endpoint}): {exc}")
                continue
            await rt._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
            if asr_ev.text.strip():
                info = await rt.submit_text(asr_ev.text, source="voice", wait=False)
                triggered.append({"text": asr_ev.text, **info})
    return triggered


async def flush_vad_audio(
    rt: "SkyDiveRuntime",
    sample_rate: int | None = None,
) -> list[dict[str, Any]]:
    rate = sample_rate or rt.cfg.vad.sample_rate
    triggered: list[dict[str, Any]] = []
    for ev in rt.vad.flush():
        if ev.kind == "speech_end":
            await rt._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
            try:
                asr_ev = await rt.asr.transcribe(ev.pcm, rate)
            except Exception as exc:
                await rt._emit("error", stage="asr", message=f"ASR failed ({rt.cfg.asr.endpoint}): {exc}")
                continue
            await rt._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
            if asr_ev.text.strip():
                info = await rt.submit_text(asr_ev.text, source="voice", wait=False)
                triggered.append({"text": asr_ev.text, **info})
    return triggered


async def run_partial_speech_step(
    rt: "SkyDiveRuntime",
    partial_text: str,
    *,
    wait: bool = False,
    allow_instant_match: bool = True,
) -> dict[str, Any]:
    """Run one safe speculative action while the user is still speaking."""
    text = partial_text.strip()
    if not rt.cfg.agent.early_action_on_partial or not text:
        return {"status": "skipped", "reason": "disabled_or_empty"}

    if is_revoke_partial(text):
        rt._pending_partial_text = None
        if rt._prefill_task is not None and not rt._prefill_task.done():
            rt._prefill_task.cancel()
            await asyncio.gather(rt._prefill_task, return_exceptions=True)
            rt._prefill_task = None
        if rt._active_task is not None and not rt._active_task.done():
            await rt.stop_current(reason="revoked_by_partial_speech")
        print(f"[EARLY REVOKE] Cancelled in-flight action on partial: {text!r}", flush=True)
        return {"status": "revoked", "partial": text}

    instant_cmd = (
        match_instant_partial_prep(text, target=rt._resolved_target())
        if allow_instant_match
        else None
    )
    if instant_cmd is not None:
        sig = instant_cmd.raw.lower()
        if sig in rt._early_instant_history:
            reason = "already_cleared" if instant_cmd.verb == "clear" else "already_opened"
            return {"status": "early_noop", "partial": text, "reason": reason}
        rt._early_instant_history.add(sig)
        rt._pending_partial_text = None
        if rt._active_task is not None and not rt._active_task.done() and rt._state == "early_acting":
            await rt.stop_current(reason="superseded_by_instant_partial")
        rt.history.log_user_input(text, source="voice_partial")
        await rt._emit("action.emit", step=1, raw=instant_cmd.raw, verb=instant_cmd.verb, args=instant_cmd.args)
        res = await rt.executor.execute(instant_cmd, rt._latest_frame)
        await rt._emit("action.result", step=1, **res.to_dict())
        rt.history.log_actions(1, instant_cmd.raw, [res])
        evicted = rt.memory.append_user(
            f"[MODE: FAST_ACTION]\nTrigger: partial_speech (instant action)\n"
            f"Partial user speech: {text}",
            frame=None,
            tag="fast_partial_instant",
        )
        if evicted:
            st = rt.memory.stats()
            rt.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
        rt.memory.append_assistant(instant_cmd.raw, tag="fast_partial_instant_reply")
        rt.last_action_finished_at = time.monotonic()
        print(f"[EARLY INSTANT] {res.elapsed_ms:.1f}ms -> {instant_cmd.raw}", flush=True)
        return {"status": "early_acted", "partial": text, "instant": True, "actions": [res.to_dict()]}

    if rt._active_task is not None and not rt._active_task.done():
        # Never cancel an active request just because the utterance grew longer;
        # queue the latest stable prefix so the next turn picks it up cleanly.
        rt._pending_partial_text = text
        return {"status": "queued", "partial": text}

    if rt._prefill_task is not None and not rt._prefill_task.done():
        rt._prefill_task.cancel()
        await asyncio.gather(rt._prefill_task, return_exceptions=True)
        rt._prefill_task = None

    rt._cancel_event.clear()
    rt._resume_event.set()
    rt._pending_partial_text = None
    rt._current_goal = f"[partial] {text}"
    rt._state = "early_acting"
    rt.history.log_user_input(text, source="voice_partial")
    rt._active_task = asyncio.create_task(
        rt._run_goal(text, source="voice_partial", early_partial=True)
    )
    if wait:
        return await rt._active_task
    return {"status": "early_started", "partial": text}
