"""Unit tests for Phase 2 optimizations (#5 local fast-lane & command queue, #8 clipboard paste & clean prefill)."""
from __future__ import annotations

import asyncio

from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.actions.parser import match_local_fast_lane
from skydive_agent.actions import windows_executor as we
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.config import AgentConfig, AppConfig, ContextConfig, LLMConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.types import ActionCommand, ActionResult


class _MockASR:
    async def transcribe(self, pcm: bytes, sample_rate: int = 16000) -> str:
        return ""


class _ForbiddenLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.last_usage = {}
        self.last_ttft_ms = 1.0

    async def stream_fast_action(self, messages):
        self.calls += 1
        raise AssertionError("Zero-LLM fast-lane should not call LLM")
        yield ""  # pragma: no cover

    async def reflect_low_thinking(self, messages):
        raise AssertionError("Zero-LLM fast-lane should not call reflector")


def test_match_local_fast_lane_hits_standalone_and_rejects_compound() -> None:
    # Standalone unambiguous commands -> deterministic fast-lane hits
    assert [c.raw for c in match_local_fast_lane("打开记事本", target="windows") or []] == ['open_app "Notepad"']
    assert [c.raw for c in match_local_fast_lane("鱼鱼，帮我打开 B站吧", target="windows") or []] == ['open_url "https://www.bilibili.com"']
    assert [c.raw for c in match_local_fast_lane("音量大一点", target="windows") or []] == ["press volume_up"]
    assert [c.raw for c in match_local_fast_lane("静音", target="windows") or []] == ["press volume_mute"]
    assert [c.raw for c in match_local_fast_lane("暂停播放", target="windows") or []] == ["press media_play_pause"]
    assert [c.raw for c in match_local_fast_lane("保存一下", target="windows") or []] == ["hotkey ctrl+s"]
    assert [c.raw for c in match_local_fast_lane("保存一下", target="macos") or []] == ["hotkey cmd+s"]
    assert [c.raw for c in match_local_fast_lane("刷新页面", target="windows") or []] == ["press f5"]
    assert [c.raw for c in match_local_fast_lane("刷新页面", target="macos") or []] == ["hotkey cmd+r"]
    assert [c.raw for c in match_local_fast_lane("回到桌面", target="windows") or []] == ["hotkey win+d"]
    assert match_local_fast_lane("回到桌面", target="macos") is None
    assert [c.raw for c in match_local_fast_lane("往下滑", target="windows") or []] == ["press pagedown"]

    # Compound / multi-step / questions MUST NOT be intercepted
    assert match_local_fast_lane("打开记事本并输入鱼鱼基准测试-2026", target="windows") is None
    assert match_local_fast_lane("打开计算器算一下 240 - 65", target="windows") is None
    assert match_local_fast_lane("帮我打开浏览器搜索今天的天气", target="windows") is None
    assert match_local_fast_lane("怎么保存文件？", target="windows") is None
    assert match_local_fast_lane("清空当前记事本内容然后按 Ctrl+S 保存", target="windows") is None


def test_runtime_local_fast_lane_executes_with_zero_llm_calls(tmp_path) -> None:
    executed: list[str] = []

    async def _exec(cmd: ActionCommand, _frame) -> ActionResult:
        executed.append(cmd.raw)
        return ActionResult(command=cmd, ok=True, simulated=True)

    llm = _ForbiddenLLM()
    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        context=ContextConfig(runs_dir=str(tmp_path / "runs"), persistent_desktop_memory=False),
        agent=AgentConfig(
            device_target="windows",
            local_fast_lane_enabled=True,
            macro_replay_enabled=False,
        ),
    )
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=_MockASR(),
        executor=CallbackExecutor(_exec),
        history=HistoryStore(tmp_path / "runs", session_id="fast-lane"),
    )
    res = asyncio.run(rt.submit_text("帮我把音量调大一下", wait=True))
    assert res["status"] == "completed"
    assert res.get("fast_lane") is True
    assert executed == ["press volume_up"]
    assert llm.calls == 0
    asyncio.run(rt.aclose())


def test_runtime_queues_followup_commands_while_running_and_revokes_on_stop(tmp_path) -> None:
    async def _scenario() -> None:
        gate = asyncio.Event()
        executed: list[str] = []

        async def _exec(cmd: ActionCommand, _frame) -> ActionResult:
            executed.append(cmd.raw)
            if cmd.raw == 'open_app "Calculator"':
                await gate.wait()
            return ActionResult(command=cmd, ok=True, simulated=True)

        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            context=ContextConfig(runs_dir=str(tmp_path / "runs"), persistent_desktop_memory=False),
            agent=AgentConfig(
                device_target="windows",
                local_fast_lane_enabled=True,
                queue_commands_while_running=True,
                macro_replay_enabled=False,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=_ForbiddenLLM(),
            asr=_MockASR(),
            executor=CallbackExecutor(_exec),
            history=HistoryStore(tmp_path / "runs", session_id="cmd-queue"),
        )

        # 1. Start task #1 (holds at gate)
        r1 = await rt.submit_text("打开计算器", wait=False)
        assert r1["status"] == "started"
        await asyncio.sleep(0.05)

        # 2. Submit task #2 while task #1 is running -> queued, not aborted!
        r2 = await rt.submit_text("静音", wait=False)
        assert r2["status"] == "queued"
        assert r2["queue_depth"] == 1
        assert rt.queued_command_count == 1

        # 3. Release task #1 -> task #2 drains and executes cleanly right after!
        gate.set()
        for _ in range(40):
            if len(executed) >= 2 and rt.is_idle:
                break
            await asyncio.sleep(0.02)
        assert executed == ['open_app "Calculator"', "press volume_mute"]

        # 4. Now verify pure stop word immediately cancels running task & clears queue
        gate.clear()
        await rt.submit_text("打开计算器", wait=False)
        await asyncio.sleep(0.05)
        await rt.submit_text("刷新", wait=False)
        assert rt.queued_command_count == 1
        stop_res = await rt.submit_text("停下", wait=False)
        assert stop_res["status"] == "stopped"
        assert rt.queued_command_count == 0
        await rt.aclose()

    asyncio.run(_scenario())


def test_windows_clipboard_paste_routing_and_restore(monkeypatch) -> None:
    assert we.should_use_clipboard_paste("240-65") is False
    assert we.should_use_clipboard_paste("128*45+360") is False
    assert we.should_use_clipboard_paste("鱼鱼基准测试-2026") is True
    assert we.should_use_clipboard_paste("test@example.com") is True
    assert we.should_use_clipboard_paste("line1\nline2") is True

    # Simulate Win32 clipboard read/write & SendInput to verify Ctrl+V order and prior clipboard restore
    clip_state = {"val": "USER_ORIGINAL_CLIP"}
    writes: list[str] = []
    sent_vks: list[tuple[int, bool]] = []

    monkeypatch.setattr(we.sys, "platform", "win32")
    monkeypatch.setattr(we, "check_windows_uipi_target", lambda *_a, **_kw: (True, "ok"))
    monkeypatch.setattr(we.time, "sleep", lambda _s: None)
    monkeypatch.setattr(we, "_read_win32_clipboard_text", lambda: clip_state["val"])

    def _fake_write(txt: str) -> bool:
        writes.append(txt)
        clip_state["val"] = txt
        return True

    monkeypatch.setattr(we, "_write_win32_clipboard_text", _fake_write)

    # Gate 1 Stage B: rust_authority_only=False and Python private input entries are circuit-broken.
    import pytest

    with pytest.raises(ValueError, match="rust_authority_only=False"):
        we.WindowsExecutor(rust_authority_only=False)

    ex_disconnected = we.WindowsExecutor()
    with pytest.raises(ValueError, match="cannot be disabled"):
        ex_disconnected.rust_authority_only = False
    cmd = ActionCommand(verb="type", args={"text": "你好\n世界"}, raw='type "你好\\n世界"')
    res_disconnected = asyncio.run(ex_disconnected.execute(cmd, None))
    assert res_disconnected.ok is False
    assert res_disconnected.error and "rust_authority_disconnected" in res_disconnected.error

    with pytest.raises(RuntimeError, match="Stage B"):
        ex_disconnected._send_inputs([])
    with pytest.raises(RuntimeError, match="Stage B"):
        ex_disconnected._exec_win32_sync(cmd, None)
    with pytest.raises(RuntimeError, match="Stage B"):
        ex_disconnected._move_abs(10, 20)
    with pytest.raises(RuntimeError, match="Stage B"):
        ex_disconnected._paste_text_via_clipboard("你好\n世界")

    bridge_calls: list[ActionCommand] = []

    async def _mock_rust_bridge(c: ActionCommand, _frame: Any) -> Any:
        bridge_calls.append(c)
        # Rust authority path performs clipboard write + atomic Ctrl+V + original clipboard restore
        text = str(c.args.get("text", ""))
        assert we.should_use_clipboard_paste(text) is True
        saved = we._read_win32_clipboard_text()
        normalized = text.replace("\r\n", "\n").replace("\n", "\r\n")
        assert we._write_win32_clipboard_text(normalized) is True
        sent_vks.extend([(0x11, False), (ord("V"), False), (ord("V"), True), (0x11, True)])
        if saved is not None:
            assert we._write_win32_clipboard_text(saved) is True
        return we.ActionResult(command=c, ok=True, elapsed_ms=0.5)

    ex = we.WindowsExecutor(rust_bridge=_mock_rust_bridge)
    res = asyncio.run(ex.execute(cmd, None))
    assert res.ok is True
    assert len(bridge_calls) == 1 and bridge_calls[0].verb == "type"
    assert writes == ["你好\r\n世界", "USER_ORIGINAL_CLIP"]
    assert clip_state["val"] == "USER_ORIGINAL_CLIP"
    assert sent_vks == [(0x11, False), (ord("V"), False), (ord("V"), True), (0x11, True)]


def test_prefill_skips_anthropic_dummy_and_logs_exception_class(tmp_path, capsys) -> None:
    # 1. Anthropic endpoint advertises supports_prefill_cache=False and clears needs_prefill silently
    llm_anth = UnifiedDualModeLLM(
        LLMConfig(dialect="deepseek_anthropic", base_url="https://api.deepseek.com/anthropic", model="DeepSeek-V4.1-Flash")
    )
    assert llm_anth.supports_prefill_cache is False

    rt = SkyDiveRuntime(
        AppConfig(
            vad=VADConfig(backend="energy"),
            context=ContextConfig(runs_dir=str(tmp_path / "runs"), persistent_desktop_memory=False, prefill_on_rollover=True),
        ),
        llm=llm_anth,
        asr=_MockASR(),
        history=HistoryStore(tmp_path / "runs", session_id="prefill-anth"),
    )
    rt.memory._needs_prefill = True
    rt._schedule_background_prefill()
    assert rt._prefill_task is None
    assert rt.memory.needs_prefill is False
    assert "[PREFILL]" not in capsys.readouterr().out
    asyncio.run(rt.aclose())

    # 2. Empty-message prefill exception logs exception class name (never blank "[PREFILL WARN] ")
    class _EmptyErrLLM:
        supports_prefill_cache = True
        async def prefill_cache(self, messages):
            raise TimeoutError("")

    async def _run_err() -> None:
        rt2 = SkyDiveRuntime(
            AppConfig(
                vad=VADConfig(backend="energy"),
                context=ContextConfig(runs_dir=str(tmp_path / "runs2"), persistent_desktop_memory=False, prefill_on_rollover=True),
            ),
            llm=_EmptyErrLLM(),
            asr=_MockASR(),
            history=HistoryStore(tmp_path / "runs2", session_id="prefill-err"),
        )
        rt2.memory._needs_prefill = True
        rt2._schedule_background_prefill()
        assert rt2._prefill_task is not None
        await rt2._prefill_task
        await rt2.aclose()

    asyncio.run(_run_err())
    out = capsys.readouterr().out
    assert "[PREFILL WARN] TimeoutError" in out
