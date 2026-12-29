"""Unit tests for Step 1: Windows UIA bounds/patterns, AISpeech idle VRAM unload, and ROI zoom."""
from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from skydive_agent.actions.parser import LineActionParser, parse_action_line
from skydive_agent.actions.windows_uia import (
    execute_uia_action,
    format_uia_elements,
    get_uia_snapshot_entry,
    store_uia_snapshot,
)
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import _redact_action_for_log
from skydive_agent.audio.asr import AISpeechASR, DynamicASR
from skydive_agent.config import ASRConfig, load_config
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _make_jpeg(w: int, h: int, color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def test_config_toml_defaults_to_lazy_aispeech_and_idle_unload() -> None:
    repo_cfg = Path(__file__).resolve().parents[1] / "config.toml"
    cfg = load_config(repo_cfg)
    assert cfg.asr.aispeech_prewarm is False
    assert cfg.asr.aispeech_idle_unload_s == pytest.approx(300.0)
    assert cfg.asr.aispeech_dynamic_hotwords is True
    assert cfg.agent.uia_max_depth == 10
    assert cfg.agent.roi_zoom_enabled is True


def test_uia_bounds_offset_and_out_of_crop_filtering() -> None:
    # Secondary monitor at (-1920, 0, 1920, 1080) scaled down to 960x540 screenshot
    elements = [
        {"type": "Button", "name": "Run", "automation_id": "btnRun", "cx": -960, "cy": 540, "enabled": True},
        {"type": "Button", "name": "PrimaryOnly", "automation_id": "btnPri", "cx": 400, "cy": 300, "enabled": True},
        {"type": "Edit", "name": "Query", "automation_id": "txtQ", "cx": -1440, "cy": 270, "enabled": True},
    ]
    rendered = format_uia_elements(
        elements,
        bounds=(-1920, 0, 1920, 1080),
        frame_width=960,
        frame_height=540,
        store_snapshot=True,
    )
    assert "PrimaryOnly" not in rendered
    assert "1. Button 'Run' @(480,270) id=btnRun" in rendered
    assert "2. Edit 'Query' @(240,135) id=txtQ" in rendered

    snap1 = get_uia_snapshot_entry(1)
    snap2 = get_uia_snapshot_entry(2)
    assert snap1 is not None and (snap1["screen_cx"], snap1["screen_cy"]) == (-960, 540)
    assert snap2 is not None and (snap2["frame_cx"], snap2["frame_cy"]) == (240, 135)


def test_uia_direct_invoke_and_fallback_modes() -> None:
    invoked: list[str] = []
    typed_vals: list[str] = []

    class _InvokePat:
        def Invoke(self) -> None:
            invoked.append("ok")

    class _ValuePat:
        IsReadOnly = False

        def SetValue(self, val: str) -> None:
            typed_vals.append(val)

    class _NativeButton:
        def GetInvokePattern(self) -> _InvokePat:
            return _InvokePat()

    class _NativeEdit:
        def SetFocus(self) -> None:
            invoked.append("focus")

        def GetValuePattern(self) -> _ValuePat:
            return _ValuePat()

    class _CanvasCustomCtrl:
        pass

    store_uia_snapshot({
        1: {"index": 1, "type": "Button", "name": "OK", "automation_id": "ok", "screen_cx": 500, "screen_cy": 300, "frame_cx": 250, "frame_cy": 150, "control": _NativeButton()},
        2: {"index": 2, "type": "Edit", "name": "Input", "automation_id": "inp", "screen_cx": 600, "screen_cy": 320, "frame_cx": 300, "frame_cy": 160, "control": _NativeEdit()},
        3: {"index": 3, "type": "Button", "name": "CanvasBtn", "automation_id": "", "screen_cx": 700, "screen_cy": 400, "frame_cx": 350, "frame_cy": 200, "control": _CanvasCustomCtrl()},
    })

    r1 = execute_uia_action("click_element", 1)
    assert r1 == {"mode": "native", "screen_pt": (500, 300)}
    assert invoked == ["ok"]

    r2 = execute_uia_action("set_text", 2, "鱼control Rust")
    assert r2 == {"mode": "native", "screen_pt": (600, 320)}
    assert typed_vals == ["鱼control Rust"]

    r3 = execute_uia_action("click_element", 3)
    assert r3 == {"mode": "fallback_click", "screen_pt": (700, 400)}

    r4 = execute_uia_action("set_text", 3, "fallback")
    assert r4 == {"mode": "fallback_type", "screen_pt": (700, 400)}

    with pytest.raises(ValueError, match="not present"):
        execute_uia_action("click_element", 99)


def test_parser_and_log_redaction_for_uia_verbs() -> None:
    c1 = parse_action_line("click_element 3")
    assert c1 is not None and c1.verb == "click_element" and c1.args == {"id": 3}

    c2 = parse_action_line("click_element #12 # inline comment")
    assert c2 is not None and c2.verb == "click_element" and c2.args == {"id": 12}

    c3 = parse_action_line('set_text 4 "It\'s working — 100%"')
    assert c3 is not None and c3.verb == "set_text" and c3.args == {"id": 4, "text": "It's working — 100%"}

    lp = LineActionParser()
    dsml = '<|DSML|invoke name="set_text"><|DSML|parameter name="id">2</|DSML|parameter><|DSML|parameter name="text">hello</|DSML|parameter></|DSML|invoke>\n'
    parsed = lp.feed(dsml)
    assert len(parsed) == 1 and parsed[0].verb == "set_text" and parsed[0].args == {"id": 2, "text": "hello"}

    redacted = _redact_action_for_log('set_text 2 "my-secret-password"')
    assert "my-secret-password" not in redacted
    assert "<redacted" in redacted


def test_aispeech_idle_unload_and_mid_generation_safety(monkeypatch) -> None:
    cfg = ASRConfig(mode="dual", aispeech_prewarm=False, aispeech_idle_unload_s=0.08, aispeech_dynamic_hotwords=True)
    engine = AISpeechASR(cfg)

    emptied: list[bool] = []

    class _FakeCuda:
        @staticmethod
        def empty_cache() -> None:
            emptied.append(True)

    class _FakeTorch:
        cuda = _FakeCuda()

    engine._model = object()
    engine._processor = object()
    engine._torch = _FakeTorch()
    engine._device = "cuda"

    assert engine.is_loaded is True
    engine._touch_activity()
    time.sleep(0.18)
    assert engine.is_loaded is False
    assert emptied == [True]

    # Verify active generation lock blocks premature unload
    engine._model = object()
    engine._processor = object()
    with engine._gen_lock:
        engine._last_used_at = time.monotonic() - 10.0
        engine._on_idle_timer()
        assert engine.is_loaded is True
    engine.unload()
    assert engine.is_loaded is False

    dyn = DynamicASR(cfg, aispeech_asr=engine)
    assert dyn.is_aispeech_loaded() is False

    import skydive_agent.audio.asr as asr_mod

    monkeypatch.setattr(asr_mod, "collect_visible_window_hotwords", lambda max_chars=240: "Visual Studio Code, Antigravity")
    prompt = engine._build_effective_prompt()
    assert "Active desktop windows: Visual Studio Code, Antigravity." in prompt


def test_roi_crop_and_bounds_preservation(tmp_path: Path) -> None:
    raw_jpg = _make_jpeg(1920, 1080)
    orig = ScreenFrame(jpeg_bytes=raw_jpg, width=1920, height=1080, seq=1, bounds=(-1920, 0, 1920, 1080))

    store = HistoryStore(tmp_path, session_id="bounds-test")
    saved = store.save_frame(orig, label="init")
    assert saved.bounds == (-1920, 0, 1920, 1080)

    scaled = SkyDiveRuntime._downscale_frame(saved, 1280, jpeg_quality=65)
    assert scaled.width == 1280
    assert scaled.bounds == (-1920, 0, 1920, 1080)

    cmd = ActionCommand(verb="click", args={"x": 1200, "y": 680}, raw="click 1200 680")
    annotated, pt = SkyDiveRuntime._annotate_pointer_marker(scaled, [ActionResult(command=cmd, ok=True)], coord_space="pixel")
    assert annotated is not None and annotated.bounds == (-1920, 0, 1920, 1080)
    assert pt == (1200, 680)

    roi_frame, box = SkyDiveRuntime._crop_pointer_roi(annotated, pt, roi_size=512, coord_space="pixel")
    assert roi_frame is not None and box is not None
    assert (roi_frame.width, roi_frame.height) == (512, 512)
    assert box[2] - box[0] == 512 and box[3] - box[1] == 512
    assert box[1] >= 0 and box[2] <= annotated.width

    # Small frames skip redundant ROI attachment
    small = ScreenFrame(jpeg_bytes=_make_jpeg(400, 300), width=400, height=300, seq=2)
    roi_none, box_none = SkyDiveRuntime._crop_pointer_roi(small, (200, 150), roi_size=512, coord_space="pixel")
    assert roi_none is None and box_none is None
def test_click_text_parse_and_wire_translation() -> None:
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.api.session_wire import translate_command_to_skydive

    cmd = parse_action_line('click_text "撤回"')
    assert cmd is not None
    assert cmd.verb == "click_text"
    assert cmd.args["text"] == "撤回"

    frame = ScreenFrame(jpeg_bytes=_make_jpeg(1280, 720), width=1280, height=720, seq=3)
    wire, target = translate_command_to_skydive(cmd, frame, coord_space="pixel")
    assert wire == 'click_text "撤回"'
    assert target is None
def test_config_and_toml_capture_resolution_aligned_with_rust() -> None:
    from skydive_agent.config import AgentConfig, load_config

    defaults = AgentConfig()
    assert defaults.watch_max_edge == 1280
    assert defaults.jpeg_quality == 62

    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "config.toml")
    assert cfg.agent.watch_max_edge == 1280
    assert cfg.agent.jpeg_quality == 62


def test_session_wire_preserves_model_frame_coord_space_for_local_exec_and_uia_cursor() -> None:
    import asyncio
    from types import SimpleNamespace
    from skydive_agent.actions.windows_uia import store_uia_snapshot
    from skydive_agent.api.session_wire import _SkydiveWireExecutor

    emitted: list[tuple[str, dict]] = []
    exec_calls: list[tuple[ActionCommand, ScreenFrame | None]] = []

    class _FakeLocalExec:
        async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
            exec_calls.append((cmd, frame))
            return ActionResult(command=cmd, ok=True, elapsed_ms=1.0)

    app_frame = ScreenFrame(
        jpeg_bytes=_make_jpeg(1280, 720),
        width=1280,
        height=720,
        seq=9,
        bounds=(0, 0, 1920, 1080),
    )
    model_frame = ScreenFrame(
        jpeg_bytes=_make_jpeg(800, 450),
        width=800,
        height=450,
        seq=9,
    )

    async def _emit(kind: str, **data: object) -> None:
        emitted.append((kind, dict(data)))

    cfg = SimpleNamespace(agent=SimpleNamespace(coord_space="pixel", virtual_cursor=True))
    fake_session = SimpleNamespace(
        base_runtime=SimpleNamespace(cfg=cfg),
        runtime=SimpleNamespace(cfg=cfg),
        latest_app_frame=app_frame,
        mode="drive",
        display_id=0,
        client_capabilities={"virtual_cursor"},
        _resolved_target=lambda: "windows",
        emit=_emit,
    )
    wire_exec = _SkydiveWireExecutor(fake_session)  # type: ignore[arg-type]
    wire_exec._local_executor = lambda: _FakeLocalExec()  # type: ignore[method-assign]

    async def _run() -> None:
        # 1) mouse_down / stroke in model_frame (800x450) must NOT receive 1280x720 frame
        cmd_md = ActionCommand(verb="mouse_down", args={"x": 400, "y": 225}, raw="mouse_down 400 225")
        res_md = await wire_exec.execute(cmd_md, model_frame)
        assert res_md.ok
        assert exec_calls[-1][1] is not None
        assert (exec_calls[-1][1].width, exec_calls[-1][1].height) == (800, 450)
        assert exec_calls[-1][1].bounds == (0, 0, 1920, 1080)

        # 2) click_element virtual cursor must normalize against model_frame (800x450), not app_frame (1280x720)
        store_uia_snapshot({
            1: {
                "index": 1,
                "type": "Button",
                "name": "撤回",
                "screen_cx": 960,
                "screen_cy": 540,
                "frame_cx": 400,
                "frame_cy": 225,
                "enabled": True,
            }
        })
        cmd_ce = ActionCommand(verb="click_element", args={"id": 1}, raw="click_element 1")
        res_ce = await wire_exec.execute(cmd_ce, model_frame)
        assert res_ce.ok

    asyncio.run(_run())
    cursor_evs = [d for kind, d in emitted if kind == "cursor.move"]
    assert len(cursor_evs) == 1
    assert cursor_evs[0]["nx"] == 0.5
    assert cursor_evs[0]["ny"] == 0.5
    assert cursor_evs[0]["x"] == 640
    assert cursor_evs[0]["y"] == 360
def test_session_wire_logs_rust_ocr_note_and_stale_guard_metrics(capsys) -> None:
    import asyncio
    from types import SimpleNamespace
    from skydive_agent.api.session_wire import _SkydiveWireExecutor

    metrics: list[tuple[str, dict]] = []
    replies = iter([
        {"ok": True, "exec_ms": 12.4, "note": "ocr_snap:撤回@(512,268) shift=10.2px"},
        {"ok": True, "exec_ms": 9.1, "note": "click_text:撤回->撤回@(512,268)[seq=7]"},
        {"ok": False, "exec_ms": 0.4, "error": "stale_frame: foreground_window_changed (frame_hwnd=1, cur_hwnd=2)"},
    ])
    seq_counter = {"n": 0}

    async def _emit(kind: str, **data: object) -> None:
        return None

    async def _set_label(label: str, detail: str | None = None) -> None:
        return None

    async def _request_cmd(cmd_id: str, item: dict, timeout: float = 30.0) -> dict:
        return next(replies)

    def _next_cmd_id() -> str:
        seq_counter["n"] += 1
        return f"cmd_{seq_counter['n']}"

    def _log_metric(kind: str, **fields: object) -> None:
        metrics.append((kind, dict(fields)))

    app_frame = ScreenFrame(jpeg_bytes=_make_jpeg(1280, 720), width=1280, height=720, seq=7)
    cfg = SimpleNamespace(
        agent=SimpleNamespace(
            coord_space="pixel",
            virtual_cursor=False,
            normalized_pointer_offset_x=0.0,
            normalized_pointer_offset_y=0.0,
        )
    )
    rt = SimpleNamespace(cfg=cfg, llm=SimpleNamespace(last_ttft_ms=120.0))
    fake_session = SimpleNamespace(
        base_runtime=rt,
        runtime=rt,
        _realtime=None,
        latest_app_frame=app_frame,
        latest_app_seq=7,
        mode="drive",
        display_id=0,
        client_capabilities=set(),
        _resolved_target=lambda: "windows",
        emit=_emit,
        set_label=_set_label,
        request_cmd=_request_cmd,
        next_cmd_id=_next_cmd_id,
        consume_asr_elapsed_ms=lambda: None,
        _log_metric=_log_metric,
    )
    wire_exec = _SkydiveWireExecutor(fake_session)  # type: ignore[arg-type]

    async def _run() -> None:
        r1 = await wire_exec.execute(ActionCommand(verb="click", args={"x": 502, "y": 265}, raw="click 502 265"), app_frame)
        r2 = await wire_exec.execute(ActionCommand(verb="click_text", args={"text": "撤回"}, raw='click_text "撤回"'), app_frame)
        r3 = await wire_exec.execute(ActionCommand(verb="click", args={"x": 300, "y": 200}, raw="click 300 200"), app_frame)
        assert r1.ok and r2.ok and (not r3.ok)

    asyncio.run(_run())
    out = capsys.readouterr().out
    assert "[OCR/CLICK] click (cmd_1): ocr_snap:撤回@(512,268) shift=10.2px" in out
    assert "[OCR/CLICK] click_text (cmd_2): click_text:撤回->撤回@(512,268)[seq=7]" in out
    assert "[CLICK GUARD] click (cmd_3) blocked: stale_frame:" in out

    assert len(metrics) == 3
    assert metrics[0][0] == "click_grounding"
    assert metrics[0][1]["event"] == "ocr_snap"
    assert metrics[0][1]["shift_px"] == 10.2
    assert metrics[1][1]["event"] == "ocr_click_text"
    assert metrics[2][1]["event"] == "stale_frame"
    assert metrics[2][1]["ok"] is False
def test_hollow_red_ring_keeps_center_pixel_unobstructed_and_second_look_zoom() -> None:
    from PIL import Image as _Img
    from skydive_agent.agent.frame_ops import annotate_pointer_marker, crop_second_look_roi

    # Solid blue canvas (20, 40, 220): hollow ring must leave exact click center blue (not red-filled!)
    im = _Img.new("RGB", (1280, 720), (20, 40, 220))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    frame = ScreenFrame(jpeg_bytes=buf.getvalue(), width=1280, height=720, seq=1)
    cmd = ActionCommand(verb="click", args={"x": 640, "y": 360}, raw="click 640 360")
    annotated, pt = annotate_pointer_marker(frame, [ActionResult(command=cmd, ok=True)], coord_space="pixel")
    assert annotated is not None and pt == (640, 360)

    out_im = _Img.open(io.BytesIO(annotated.jpeg_bytes)).convert("RGB")
    center_r, _, center_b = out_im.getpixel((640, 360))
    assert center_b > 150 and center_r < 80, f"center pixel should stay unobstructed blue, got {(center_r, center_b)}"
    # Ring edge at radius 16 should be red
    ring_r, _, ring_b = out_im.getpixel((640 + 16, 360))
    assert ring_r > 160 and ring_b < 80, f"ring perimeter should be red, got {(ring_r, ring_b)}"

    zoom_frame, box = crop_second_look_roi(annotated, pt, crop_w=480, crop_h=270, zoom=2.0)
    assert zoom_frame is not None and box == (400, 225, 880, 495)
    assert zoom_frame.width % 14 == 0 and zoom_frame.height % 14 == 0
    assert zoom_frame.width >= 952 and zoom_frame.height >= 532


def test_fast_first_reflect_mode_skips_slow_reflect_on_clean_gui_done(tmp_path: Path) -> None:
    import asyncio
    from typing import Any, AsyncIterator
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig
    from skydive_agent.llm.client import LLMCallResult

    class _CleanFastLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 15.0
            self.slow_calls = 0

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            yield 'click 640 360\ndone "clicked"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            self.slow_calls += 1
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

        async def aclose(self) -> None:
            return None

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.reflect_mode = "fast_first"

    llm = _CleanFastLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR())
    res = asyncio.run(rt.submit_text("Click center", source="text", wait=True))
    assert res["status"] == "completed"
    assert llm.slow_calls == 0


def test_idle_voice_gate_drops_ambient_and_passes_direct_commands() -> None:
    import asyncio
    from collections import deque
    from types import SimpleNamespace
    from skydive_agent.api.session_wire import _is_voice_filler
    from skydive_agent.api.skydive_session import SkydiveAppSession

    # Expanded 0ms filler filter drops ambient fragments observed in brain.log
    for frag in ("The", "PP", "PPP", "So", "By"):
        assert _is_voice_filler(frag)

    gate_calls: list[str] = []
    metrics: list[tuple[str, dict]] = []

    async def _fake_gate(sys_p: str, user_p: str, *, max_tokens: int = 4, timeout_s: float = 2.5) -> str:
        gate_calls.append(user_p)
        last_line = user_p.splitlines()[-1] if user_p else ""
        return "否" if "36像素" in last_line else "是"

    fake_self = SimpleNamespace(
        runtime=SimpleNamespace(
            cfg=SimpleNamespace(agent=SimpleNamespace(idle_voice_gate_enabled=True)),
            is_idle=True,
            llm=SimpleNamespace(quick_text_gate=_fake_gate),
        ),
        _recent_voice_lines=deque(maxlen=8),
        _log_metric=lambda kind, **fields: metrics.append((kind, fields)),
    )

    async def _run() -> None:
        # 1) Direct command bypasses LLM gate with 0ms
        assert await SkydiveAppSession._should_accept_idle_voice(fake_self, "帮我打开微信") is True
        assert len(gate_calls) == 0
        # 2) Video narration rejected by binary gate
        assert await SkydiveAppSession._should_accept_idle_voice(fake_self, "这就是36像素顶部磨砂灵动岛") is False
        assert len(gate_calls) == 1
        assert metrics[-1][0] == "voice_gate" and metrics[-1][1]["accepted"] is False
        # 3) Genuine question accepted by binary gate
        assert await SkydiveAppSession._should_accept_idle_voice(fake_self, "顺便问下今天股市收盘了吗") is True
        assert metrics[-1][0] == "voice_gate" and metrics[-1][1]["accepted"] is True

    asyncio.run(_run())
def test_speed_wave_anthropic_cache_control_and_zero_thinking_reflect() -> None:
    from skydive_agent.config import LLMConfig
    from skydive_agent.llm.client import UnifiedDualModeLLM

    cfg = LLMConfig(
        base_url="https://api.deepseek.com/anthropic",
        model="DeepSeek-V4.1-Flash",
        dialect="deepseek_anthropic",
        api_key_value="k",
        reflect_reasoning_effort="none",
        reflect_max_tokens=2048,
    )
    llm = UnifiedDualModeLLM(cfg)
    long_sys = "System rule. " * 120  # >1000 chars -> gets cache_control breakpoint
    msgs = [
        {"role": "system", "content": long_sys},
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "reply 1"},
        {"role": "user", "content": "turn 2"},
    ]
    fast_p = llm.build_fast_action_payload(msgs)
    assert isinstance(fast_p["system"], list)
    assert fast_p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert fast_p["messages"][-2]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert fast_p["thinking"] == {"type": "disabled"}

    ref_p = llm.build_low_reflect_payload(msgs)
    assert ref_p["thinking"] == {"type": "disabled"}
    assert isinstance(ref_p["system"], list)


def test_speed_wave_reflect_terminal_say_skips_extra_fast_roundtrip(tmp_path: Path) -> None:
    import asyncio
    import json
    from typing import Any, AsyncIterator
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig
    from skydive_agent.llm.client import LLMCallResult

    class _ReflectTerminalSayLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 10.0
            self.fast_calls = 0
            self.slow_calls = 0

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.fast_calls += 1
            yield 'escalate "check info"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            self.slow_calls += 1
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": False,
                    "should_continue": True,
                    "next_action_plan": 'say "直接回答完毕，无需多跑一轮！" and done',
                })
            )

        async def aclose(self) -> None:
            return None

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.reflect_mode = "fast_first"

    llm = _ReflectTerminalSayLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR())
    replies: list[str] = []
    rt.on_event(lambda ev: replies.append(ev.data["text"]) if ev.type == "assistant.reply" else None)

    res = asyncio.run(rt.submit_text("查一下状态", source="voice", wait=True))
    assert res["status"] == "completed"
    assert llm.fast_calls == 1  # No wasted step-2 FAST echo roundtrip!
    assert llm.slow_calls == 1
    assert replies == ["直接回答完毕，无需多跑一轮！"]


def test_speed_wave_voice_cues_and_config_toml_speed_defaults() -> None:
    from skydive_agent.api.session_wire import _is_voice_filler
    from skydive_agent.api.skydive_session import SkydiveAppSession

    for noise in ("H", "O", "Right", "Thank", "白", "我"):
        assert _is_voice_filler(noise)
    for cue in ("别动", "别点", "往上面滑", "哪个模型好一点", "你好", "把记事本关掉"):
        assert SkydiveAppSession._matches_direct_voice_cue(cue)
    assert not SkydiveAppSession._matches_direct_voice_cue("哎呀我去这么说实话可惜了")
    assert not SkydiveAppSession._matches_direct_voice_cue("要有技能清人他玩的野")

    cfg = load_config(Path(__file__).resolve().parents[1] / "config.toml")
    assert cfg.context.max_tokens == 32768
    assert cfg.llm.reflect_reasoning_effort == "none"
    assert 250 <= cfg.vad.hangover_ms <= 450
    assert cfg.agent.post_action_settle_ms == 40
    assert cfg.agent.post_action_fresh_timeout_ms == 120
    assert cfg.agent.reflect_mode == "fast_first"
    assert cfg.agent.idle_voice_gate_enabled is True
def test_fix4_revoke_excludes_wechat_recall_and_running_guard_blocks_stray_fragments() -> None:
    import asyncio
    from collections import deque
    from types import SimpleNamespace
    from skydive_agent.agent.audio_pipeline import is_revoke_partial
    from skydive_agent.api.session_wire import _is_voice_filler
    from skydive_agent.api.skydive_session import SkydiveAppSession

    # "撤回" is a WeChat action verb, NOT an AI-abort phrase
    assert not is_revoke_partial("给我撤回")
    assert not is_revoke_partial("是你以前最爱玩的，给我撤回")
    assert is_revoke_partial("停一下")
    assert is_revoke_partial("别动")
    assert is_revoke_partial("算了")

    for frag in ("UG", "But", "Maybe", "Finish", "you", "哎呀"):
        assert _is_voice_filler(frag)

    gate_calls: list[str] = []
    metrics: list[tuple[str, dict]] = []

    async def _fake_gate(sys_p: str, user_p: str, *, max_tokens: int = 4, timeout_s: float = 2.0) -> str:
        gate_calls.append(user_p)
        return "否" if "救人" in user_p else "是"

    fake_self = SimpleNamespace(
        runtime=SimpleNamespace(
            cfg=SimpleNamespace(agent=SimpleNamespace(idle_voice_gate_enabled=True)),
            _state="running",
            _current_goal="撤回上一条微信消息",
            llm=SimpleNamespace(quick_text_gate=_fake_gate),
        ),
        _recent_voice_lines=deque(maxlen=8),
        _log_metric=lambda kind, **fields: metrics.append((kind, fields)),
    )

    async def _run() -> None:
        # 1) Explicit control/action words interrupt immediately at 0ms
        assert await SkydiveAppSession._should_interrupt_running_task(fake_self, "别动") is True
        assert await SkydiveAppSession._should_interrupt_running_task(fake_self, "撤回他") is True
        assert len(gate_calls) == 0
        # 2) Stray 1-2 word ASCII / short CJK fragments are dropped at 0ms without killing active task
        assert await SkydiveAppSession._should_interrupt_running_task(fake_self, "Toside") is False
        assert await SkydiveAppSession._should_interrupt_running_task(fake_self, "The product") is False
        assert await SkydiveAppSession._should_interrupt_running_task(fake_self, "大师") is False
        assert len(gate_calls) == 0
        # 3) Long ambient speech is filtered by running gate without aborting task
        assert await SkydiveAppSession._should_interrupt_running_task(fake_self, "照片他救人他救人他就小帅气") is False
        assert len(gate_calls) == 1

    asyncio.run(_run())


def test_fix4_wechat_weixin_resolver_and_uia_fast_fallback(tmp_path: Path, monkeypatch) -> None:
    import inspect
    from skydive_agent.actions import windows_executor as we
    from skydive_agent.actions.windows_uia import execute_uia_action, store_uia_snapshot

    # 1) WeChat resolves to Weixin.exe when installed under Program Files/Tencent/Weixin
    fake_pf = tmp_path / "ProgramFiles"
    weixin_exe = fake_pf / "Tencent" / "Weixin" / "Weixin.exe"
    weixin_exe.parent.mkdir(parents=True)
    weixin_exe.write_bytes(b"MZ")
    monkeypatch.setenv("ProgramFiles", str(fake_pf))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "pf86"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr(we.shutil, "which", lambda _n: None)
    monkeypatch.setattr(we, "_find_windows_shortcut", lambda _n: None)

    resolved = we._resolve_windows_app_target("WeChat", "WeChat")
    assert resolved == str(weixin_exe)

    # 2) execute_uia_action uses fast 80ms timeout and returns immediate fallback_click when handle missing
    sig = inspect.signature(execute_uia_action)
    assert sig.parameters["timeout_ms"].default == 80
    store_uia_snapshot({
        7: {"index": 7, "type": "Button", "name": "NoHandle", "automation_id": "", "screen_cx": 333, "screen_cy": 222, "frame_cx": 200, "frame_cy": 120}
    })
    out = execute_uia_action("click_element", 7)
    assert out == {"mode": "fallback_click", "screen_pt": (333, 222)}


def test_fix4_wan_prunes_images_before_request_and_logs_llm_fast_cache_metrics(tmp_path: Path) -> None:
    import asyncio
    import json
    from typing import Any, AsyncIterator
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig
    from skydive_agent.llm.client import LLMCallResult

    seen_img_counts: list[int] = []

    class _WanMockLLM:
        def __init__(self) -> None:
            self.cfg = SimpleNamespace(base_url="https://api.deepseek.com/anthropic")
            self._dedup_enabled = False
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 123.4

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            cnt = sum(
                1
                for m in messages
                if isinstance(m.get("content"), list)
                for part in m["content"]
                if isinstance(part, dict) and part.get("type") == "image_url"
            )
            seen_img_counts.append(cnt)
            self.last_usage = {
                "prompt_tokens": 2000,
                "completion_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 1500},
            }
            yield 'say "ok"\ndone "ok"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

        async def aclose(self) -> None:
            return None

    from types import SimpleNamespace
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = True
    cfg.agent.reflect_mode = "fast_first"

    seq = {"n": 0}
    def _prov(s: int) -> ScreenFrame:
        seq["n"] += 1
        return ScreenFrame(jpeg_bytes=_make_jpeg(640, 360), width=640, height=360, seq=seq["n"])

    llm = _WanMockLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), frame_provider=_prov)
    for i in range(4):
        res = asyncio.run(rt.submit_text(f"task {i}", source="text", wait=True))
        assert res["status"] == "completed"

    # Every single WAN request had at most 2 attached images
    assert seen_img_counts and max(seen_img_counts) <= 2, f"unexpected image counts: {seen_img_counts}"

    # metrics.jsonl contains llm_fast with prompt_tokens, cached_tokens, cache_hit_pct
    metrics_lines = [
        json.loads(ln)
        for ln in rt.history.metrics_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    llm_fast_recs = [m for m in metrics_lines if m.get("kind") == "llm_fast"]
    assert len(llm_fast_recs) == 4
    assert llm_fast_recs[-1]["prompt_tokens"] == 2000
    assert llm_fast_recs[-1]["cached_tokens"] == 1500
    assert llm_fast_recs[-1]["cache_hit_pct"] == 75.0
