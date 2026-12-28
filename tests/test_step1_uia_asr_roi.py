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
