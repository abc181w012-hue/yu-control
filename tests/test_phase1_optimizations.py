"""Regression tests for local privacy/retention and ASR helper improvements."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from skydive_agent.audio.asr import aispeech_model_installed
from skydive_agent.api.skydive_session import _redact_action_for_log
from skydive_agent.config import ASRConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.types import ScreenFrame


def test_history_store_prunes_old_and_excess_frames(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path, session_id="prune-test", frames_max_files=3, frames_max_mb=64, frames_retention_days=7.0)
    for seq in range(6):
        frame = ScreenFrame(jpeg_bytes=b"x" * 32, width=10, height=10, seq=seq, ts=time.time())
        store.save_frame(frame, label="t")
    store.prune_frames()
    files = sorted(store.frames_dir.glob("seq_*"))
    assert len(files) == 3
    assert {p.name.split("_")[1] for p in files} == {"0003", "0004", "0005"}

    old = store.frames_dir / "seq_0000_old.jpg"
    old.write_bytes(b"old")
    long_ago = time.time() - 30 * 86400
    import os

    os.utime(old, (long_ago, long_ago))
    removed = store.prune_frames()
    assert removed >= 1 and not old.exists()
    # Explicit prune also enforces byte limits.
    store.frames_max_mb = 1
    for i in range(10):
        p = store.frames_dir / f"seq_{100 + i}_big.jpg"
        p.write_bytes(b"y" * (200 * 1024))
    assert store.prune_frames() > 0
    assert sum(p.stat().st_size for p in store.frames_dir.glob("seq_*")) <= 1024 * 1024


def test_action_log_redacts_typed_text() -> None:
    assert _redact_action_for_log('type "hello world"') == 'type "<redacted 13 chars>"'
    assert _redact_action_for_log("type secret-password") == 'type "<redacted 15 chars>"'
    assert _redact_action_for_log("click 100 200") == "click 100 200"


def test_aispeech_model_installed_checks_required_files(tmp_path: Path, monkeypatch) -> None:
    import skydive_agent.audio.asr as asr_mod

    monkeypatch.setattr(asr_mod, "resolve_aispeech_dir", lambda _configured="": tmp_path)
    assert aispeech_model_installed(ASRConfig(aispeech_model_dir=str(tmp_path))) is False
    for name in ("config.json", "model.safetensors", "processor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert aispeech_model_installed(ASRConfig(aispeech_model_dir=str(tmp_path))) is True


@pytest.mark.skipif(sys.platform != "win32", reason="DPAPI is Windows-only")
def test_windows_settings_encrypt_tokens_with_dpapi(tmp_path: Path, monkeypatch) -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "windows" / "miniskydive_win.py"
    spec = importlib.util.spec_from_file_location("miniskydive_win_dpapi_test", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(mod, "_win_settings_path", lambda: settings)
    mod._save_win_settings({"token": "sk-secret-token", "asr_api_key": "asr-secret", "url": "https://example.com"})
    raw = settings.read_text(encoding="utf-8")
    assert "sk-secret-token" not in raw and "asr-secret" not in raw
    assert "dpapi:" in raw
    loaded = mod._load_saved_win_settings()
    assert loaded["token"] == "sk-secret-token"
    assert loaded["asr_api_key"] == "asr-secret"


def test_vad_speculative_pause_and_resume_events() -> None:
    from skydive_agent.audio.vad import EnergyVAD
    from skydive_agent.config import VADConfig

    cfg = VADConfig(backend="energy", sample_rate=16000, frame_ms=30, speech_dbfs=-50.0,
                    start_ms=60, hangover_ms=300, speculative_pause_ms=120, streaming_partial=False)
    vad = EnergyVAD(cfg)
    loud = (b"\x10\x27" * 480)  # 0.03s @ 16k ~ loud
    quiet = b"\x00\x00" * 480
    events = []
    for _ in range(4):
        events.extend(vad.feed(loud))
    for _ in range(6):
        events.extend(vad.feed(quiet))
    kinds = [e.kind for e in events]
    assert "speech_start" in kinds and "speech_pause" in kinds
    assert "speech_end" not in kinds  # only ~180ms silence < 300ms hangover
    events2 = vad.feed(loud)
    assert any(e.kind == "speech_resume" for e in events2)
    more = []
    for _ in range(12):
        more.extend(vad.feed(quiet))
    assert any(e.kind == "speech_end" for e in more)


def test_history_metrics_logger(tmp_path: Path) -> None:
    import json

    store = HistoryStore(tmp_path, session_id="metrics-test")
    store.log_metric("asr", elapsed_ms=123.4, chars=5, speculative=True)
    lines = store.metrics_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["kind"] == "asr" and rec["elapsed_ms"] == 123.4 and rec["speculative"] is True


def test_privacy_sensitive_title_matching() -> None:
    from skydive_agent.api.skydive_session import _is_privacy_sensitive_title

    kw = ["1Password", "Bitwarden", "Manage passwords", "密码"]
    assert _is_privacy_sensitive_title("1Password — Chrome", kw)
    assert _is_privacy_sensitive_title("Edge - Manage passwords", kw)
    assert not _is_privacy_sensitive_title("Notepad - untitled", kw)
    assert not _is_privacy_sensitive_title("", kw)


def test_uia_element_formatting_maps_to_screenshot_coords() -> None:
    from skydive_agent.actions.windows_uia import format_uia_elements

    elements = [
        {"type": "Button", "name": "Save", "automation_id": "btnSave", "cx": 1920, "cy": 1080, "enabled": True},
        {"type": "Text", "name": "plain text", "cx": 100, "cy": 100, "enabled": True},
        {"type": "Edit", "name": "File name", "cx": 960, "cy": 540, "enabled": False},
    ]
    text = format_uia_elements(elements, scale_x=0.5, scale_y=0.5, max_elements=10)
    assert '1. Button \'Save\' @(960,540) id=btnSave' in text
    assert "plain text" not in text
    assert '2. Edit \'File name\' @(480,270) disabled' in text


def test_bash_allowlist_mode_blocks_unlisted_commands(tmp_path: Path) -> None:
    import asyncio
    from skydive_agent.actions.bash_tool import check_bash_allowlist, run_safe_bash

    allow = [r"^(?:echo|dir)\b[^|;&<>]*$"]
    assert check_bash_allowlist("echo hello", allow) is None
    assert check_bash_allowlist("powershell -Command rm -rf .", allow) is not None
    res = asyncio.run(run_safe_bash("powershell -Command whoami", cwd=tmp_path, allowlist=allow))
    assert res.blocked and "slow_bash_allowlist" in (res.block_reason or "")
    res_ok = asyncio.run(run_safe_bash("echo hello-allow", cwd=tmp_path, allowlist=allow))
    assert not res_ok.blocked and res_ok.exit_code == 0


def test_self_audio_gate_suppresses_playback_echo_and_passes_new_speech() -> None:
    import numpy as np
    from skydive_agent.audio.echo_filter import SelfAudioGate

    gate = SelfAudioGate()
    rng = np.random.default_rng(7)
    ref = (rng.normal(0, 4000, 24000)).astype(np.int16)  # 1s playback reference
    gate.feed_loopback(ref.tobytes())
    echo = ref[9600 : 9600 + 960]  # 40ms delayed echo of ~40ms chunk
    assert gate.should_pass_mic(echo.tobytes()) is False
    # Uncorrelated loud speech while playback continues must pass.
    user = (rng.normal(0, 9000, 960)).astype(np.int16)
    assert gate.should_pass_mic(user.tobytes()) is True


def test_screen_frame_capture_bounds_mapping() -> None:
    from skydive_agent.actions.windows_executor import map_windows_coords
    from skydive_agent.types import ScreenFrame

    # Active-window crop at (100, 50), 640x480 screen rect, captured/scaled to 320x240.
    frame = ScreenFrame(jpeg_bytes=b"x", width=320, height=240, bounds=(100, 50, 640, 480))
    assert map_windows_coords(0, 0, frame=frame, primary_bounds=frame.bounds, coord_space="pixel") == (100, 50)
    assert map_windows_coords(319, 239, frame=frame, primary_bounds=frame.bounds, coord_space="pixel") == (739, 529)
