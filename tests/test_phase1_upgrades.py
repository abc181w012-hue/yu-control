"""Unit tests for Phase 1 upgrades:
#1 WASAPI Loopback kind=3 -> SelfAudioGate freshness/suppression
#2 crop_second_look_roi(draw_guide=True) + pre-click 2x refinement & jump rejection
#3 prompts.py aligned terminology & conditional compact trimming
#4 tree-only intermediate step routing + `look` action verb
"""
from __future__ import annotations

import asyncio
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import httpx
import numpy as np
from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent.frame_ops import crop_second_look_roi
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.session_wire import MEDIA_HEADER
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.audio.echo_filter import SelfAudioGate
from skydive_agent.config import AgentConfig, AppConfig, ContextConfig, LLMConfig, VADConfig, load_config
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.context.memory import estimate_text_tokens
from skydive_agent.llm.client import LLMCallResult, UnifiedDualModeLLM
from skydive_agent.types import ActionCommand, ScreenFrame


def _make_jpeg(w: int, h: int, color: tuple[int, int, int] = (20, 40, 180)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# #1 WASAPI Loopback (kind=3) -> SelfAudioGate
# ---------------------------------------------------------------------------
def test_self_audio_gate_loopback_freshness_decay_and_reset() -> None:
    gate = SelfAudioGate(sample_rate=24000, ring_ms=600, loopback_max_age_s=0.5)
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 4000, 14400).astype(np.int16)
    gate.feed_loopback(ref.tobytes())
    echo = ref[4800 : 4800 + 960]
    assert gate.should_pass_mic(echo.tobytes()) is False

    # Stale loopback (> loopback_max_age_s) falls back to peak meter instead of blocking forever
    gate._last_loopback_at = time.monotonic() - 1.0
    assert gate.should_pass_mic(echo.tobytes()) is True

    # Reset clears both reference ring and peak
    gate.feed_playback_peak(0.9)
    assert gate.playback_active is True
    gate.reset()
    assert gate.playback_active is False
    assert gate.should_pass_mic(echo.tobytes()) is True


def test_session_handle_binary_routes_kind3_loopback_and_suppresses_echo() -> None:
    metrics: list[tuple[str, dict[str, Any]]] = []
    fed_to_vad: list[bytes] = []

    fake_vad = SimpleNamespace(feed=lambda pcm: (fed_to_vad.append(pcm) or []))
    fake_rt = SimpleNamespace(
        cfg=SimpleNamespace(vad=VADConfig(echo_cancel_enabled=True, echo_corr_threshold=0.55)),
        vad=fake_vad,
    )
    fake_session = SimpleNamespace(
        _resolved_target=lambda: "windows",
        live_on=True,
        _realtime_active=lambda: False,
        _echo_gate=SelfAudioGate(sample_rate=24000, ring_ms=600, corr_threshold=0.55),
        _echo_suppressed_count=0,
        _last_echo_metric_at=0.0,
        _audio_logged_nonzero=True,
        runtime=fake_rt,
        _log_metric=lambda kind, **kw: metrics.append((kind, kw)),
    )

    rng = np.random.default_rng(123)
    ref = rng.normal(0, 4500, 14400).astype(np.int16)
    pkt_loop = MEDIA_HEADER.pack(3, 1.0, 1) + ref.tobytes()
    echo = ref[4800 : 4800 + 960]
    pkt_echo = MEDIA_HEADER.pack(2, 1.04, 1) + echo.tobytes()
    user_loud = rng.normal(0, 11000, 960).astype(np.int16)
    pkt_user = MEDIA_HEADER.pack(2, 1.08, 2) + user_loud.tobytes()

    async def _run() -> None:
        await SkydiveAppSession.handle_binary(fake_session, pkt_loop)
        await SkydiveAppSession.handle_binary(fake_session, pkt_echo)
        assert len(fed_to_vad) == 0, "speaker echo chunk must be blocked before Silero VAD"
        assert any(k == "echo_suppressed" and d["dropped_chunks"] >= 1 for k, d in metrics)

        await SkydiveAppSession.handle_binary(fake_session, pkt_user)
        assert len(fed_to_vad) == 1, "uncorrelated loud near-field speech must pass"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# #2 Pre-click 2x zoomed refinement (crop_second_look_roi + quick_vision_refine)
# ---------------------------------------------------------------------------
def test_second_look_draw_guide_keeps_center_unobstructed() -> None:
    frame = ScreenFrame(jpeg_bytes=_make_jpeg(1280, 720, (20, 40, 220)), width=1280, height=720, seq=1)
    zoom, box = crop_second_look_roi(frame, (640, 360), crop_w=480, crop_h=270, zoom=2.0, draw_guide=True)
    assert zoom is not None and box == (400, 225, 880, 495)
    im = Image.open(io.BytesIO(zoom.jpeg_bytes)).convert("RGB")
    cx, cy = zoom.width // 2, zoom.height // 2
    r, _, b = im.getpixel((cx, cy))
    assert b > 150 and r < 80, f"center should remain unobstructed blue, got {(r, b)}"
    rr, _, rb = im.getpixel((cx + 22, cy))
    assert rr > 150 and rb < 90, f"guide ring edge should be red, got {(rr, rb)}"


def test_quick_vision_refine_anthropic_and_openai_wire() -> None:
    seen: list[dict[str, Any]] = []

    def handler_anth(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"content": [{"type": "text", "text": "490 275"}]})

    def handler_oai(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "KEEP"}}]})

    frame = ScreenFrame(jpeg_bytes=_make_jpeg(480, 270), width=480, height=270, seq=2)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_anth)) as c1:
            llm1 = UnifiedDualModeLLM(
                LLMConfig(
                    base_url="https://api.deepseek.com/anthropic",
                    model="DeepSeek-V4.1-Flash",
                    dialect="deepseek_anthropic",
                    api_key_value="k",
                ),
                http_client=c1,
            )
            res1 = await llm1.quick_vision_refine("refine", frame)
            assert res1 == "490 275"
            assert seen[-1]["stream"] is False
            assert seen[-1]["thinking"] == {"type": "disabled"}

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_oai)) as c2:
            llm2 = UnifiedDualModeLLM(
                LLMConfig(
                    base_url="https://api.example.com/v1",
                    model="gpt-4o-mini",
                    dialect="openai",
                    api_key_value="k",
                ),
                http_client=c2,
            )
            res2 = await llm2.quick_vision_refine("refine", frame)
            assert res2 == "KEEP"
            assert seen[-1]["stream"] is False

    asyncio.run(_run())


def test_runtime_second_look_refines_keeps_rejects_jump_and_skips_anchored(tmp_path: Path) -> None:
    calls: list[str] = []

    class _MockRefineLLM:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 5.0

        async def quick_vision_refine(self, prompt: str, frame: Any, *, max_tokens: int = 32, timeout_s: float = 0.9) -> str:
            calls.append(prompt)
            return self.reply

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            yield "noop\n"

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

        async def aclose(self) -> None:
            return None

    frame = ScreenFrame(jpeg_bytes=_make_jpeg(1280, 720), width=1280, height=720, seq=1)
    cfg = AppConfig(
        agent=AgentConfig(dry_run=True, second_look_enabled=True, second_look_timeout_ms=900),
        context=ContextConfig(runs_dir=str(tmp_path / "runs")),
    )
    cmd = ActionCommand(verb="click", args={"x": 640, "y": 360}, raw="click 640 360")

    async def _run() -> None:
        # 1) Unanchored click -> refined based on 2x crop coords
        # box=(400,225,880,495), cw=480, ch=270, out=(952,532) -> (500, 300) maps near (652, 377)
        llm_ref = _MockRefineLLM("500 300")
        rt = SkyDiveRuntime(cfg, llm=llm_ref, asr=MockASR(), executor=DryRunExecutor())
        refined = await rt._maybe_second_look_refine_cmd(cmd, frame, goal="点击无字小图标", context_note="")
        assert refined.args["x"] != 640 or refined.args["y"] != 360
        assert 645 <= refined.args["x"] <= 660 and 370 <= refined.args["y"] <= 385

        # 2) Anchored click near UIA/OCR @(642,358) -> skips second_look completely (0 LLM calls)
        before_n = len(calls)
        skipped = await rt._maybe_second_look_refine_cmd(
            cmd, frame, goal="点击确定", context_note="1. Button '确定' @(642,358)"
        )
        assert len(calls) == before_n
        assert skipped.args == cmd.args

        # 3) KEEP preserves original point
        rt.llm = _MockRefineLLM("KEEP")
        kept = await rt._maybe_second_look_refine_cmd(cmd, frame, goal="点击图标", context_note="")
        assert kept.args == cmd.args

        # 4) Extreme jump (>140px) rejected safely
        rt.llm = _MockRefineLLM("0 0")
        rejected = await rt._maybe_second_look_refine_cmd(cmd, frame, goal="点击图标", context_note="")
        assert rejected.args == cmd.args

        recs = [
            json.loads(ln)
            for ln in rt.history.metrics_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        decisions = [r["decision"] for r in recs if r.get("kind") == "click_grounding" and r.get("event") == "second_look"]
        assert decisions == ["refine", "keep", "reject_jump"]
        await rt.aclose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# #3 prompts.py alignment & conditional compact trimming
# ---------------------------------------------------------------------------
def test_prompts_aligned_terms_and_compact_profile_savings() -> None:
    full_win = build_system_prompt("windows", context_window_k=32, include_watch=True, include_partial=True, prompt_profile="full")
    compact_win = build_system_prompt("windows", context_window_k=32, include_watch=False, include_partial=False, prompt_profile="compact")

    assert "128K" not in full_win and "32K sliding memory window" in full_win
    assert "red crosshair" not in full_win and "hollow red ring" in full_win
    assert "look" in full_win and "look" in compact_win

    for placeholder in (
        "__CONTEXT_WINDOW_K__",
        "__OVERLAY_VERBS_BLOCK__",
        "__DRAWING_RULES_BLOCK__",
        "__STREAMING_RULES_BLOCK__",
    ):
        assert placeholder not in full_win and placeholder not in compact_win

    assert "proactive_screen_change" in full_win and "proactive_screen_change" not in compact_win
    assert "Trigger: partial_speech" in full_win and "Trigger: partial_speech" not in compact_win
    assert len(compact_win) < len(full_win) - 2500
    assert estimate_text_tokens(compact_win) < estimate_text_tokens(full_win) - 600

    # Verify config.toml Phase 1 flags load cleanly
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.toml")
    assert cfg.vad.echo_cancel_enabled is True
    assert cfg.agent.second_look_enabled is True
    assert cfg.agent.prompt_profile == "compact"
    assert cfg.agent.perception_tier == "auto"


# ---------------------------------------------------------------------------
# #4 tree-only intermediate steps & `look` action verb
# ---------------------------------------------------------------------------
def test_parse_look_verb_and_tree_only_auto_fallback(tmp_path: Path) -> None:
    cmd_look = parse_action_line("look")
    assert cmd_look is not None and cmd_look.verb == "look"

    assert SkyDiveRuntime._goal_needs_vision("打开设置并关闭蓝牙") is False
    assert SkyDiveRuntime._goal_needs_vision("看一下这张图片是什么颜色") is True
    rich_uia = "\n".join(f"{i}. Button 'Btn{i}' @({i*40},100)" for i in range(1, 8))
    assert SkyDiveRuntime._count_ui_anchors(rich_uia) == (7, 0)

    seen_img_counts: list[int] = []
    seen_texts: list[str] = []

    class _TreeOnlyLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 8.0
            self.calls = 0

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.calls += 1
            last = messages[-1]["content"]
            if isinstance(last, list):
                img_n = sum(1 for p in last if isinstance(p, dict) and p.get("type") == "image_url")
                txt = "\n".join(str(p.get("text", "")) for p in last if isinstance(p, dict) and p.get("type") == "text")
            else:
                img_n = 0
                txt = str(last)
            seen_img_counts.append(img_n)
            seen_texts.append(txt)
            if self.calls == 1:
                yield "click_element 1\n"
            elif self.calls == 2:
                yield "look\n"
            else:
                yield 'done "finished"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

        async def aclose(self) -> None:
            return None

    cfg = AppConfig(
        context=ContextConfig(runs_dir=str(tmp_path / "runs")),
        agent=AgentConfig(
            dry_run=True,
            auto_capture_screen=True,
            reflect_mode="fast_first",
            perception_tier="auto",
            prompt_profile="compact",
            proactive_screen_watch=False,
            early_action_on_partial=False,
        ),
    )
    seq = {"n": 0}
    def _prov(s: int) -> ScreenFrame:
        seq["n"] += 1
        return ScreenFrame(jpeg_bytes=_make_jpeg(640, 360), width=640, height=360, seq=seq["n"])

    llm = _TreeOnlyLLM()
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path / "runs", session_id="tree-only-test"),
        frame_provider=_prov,
    )
    rt.pipeline.perception.extra_context_provider = lambda _f: rich_uia

    res = asyncio.run(rt.submit_text("打开设置并关闭蓝牙", source="text", wait=True))
    assert res["status"] == "completed"
    # Step 1: has screenshot; Step 2: UIA-rich -> tree-only (0 images) -> emits `look`; Step 3: screenshot restored!
    assert seen_img_counts == [1, 0, 1], f"unexpected per-step image counts: {seen_img_counts}"
    assert "[TREE-ONLY STEP]" in seen_texts[1]
    assert "[TREE-ONLY STEP]" not in seen_texts[2]
    assert "proactive_screen_change" not in rt.memory.system_prompt
    asyncio.run(rt.aclose())
