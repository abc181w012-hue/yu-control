from __future__ import annotations

import asyncio

import numpy as np

from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.context.macro_store import MacroStore
from skydive_agent.context.trajectory_store import TrajectoryStore
from skydive_agent.types import ActionCommand, ActionResult


class _NoCallLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.last_usage = {}
        self.last_ttft_ms = 1.0

    async def stream_fast_action(self, messages):
        self.calls += 1
        yield 'done "fallback"\n'

    async def reflect_low_thinking(self, messages):
        raise AssertionError("Should not call reflect during zero-VLM macro replay")


class _MockASR:
    async def transcribe(self, pcm: bytes, sample_rate: int = 16000) -> str:
        return ""


def test_macro_store_records_replays_and_demotes_on_failure(tmp_path) -> None:
    store = MacroStore(tmp_path / "macros.json", min_success_count=2)
    cmd = ActionCommand(verb="click", args={"x": 100, "y": 200}, raw="click 100 200")
    ok_res = [ActionResult(command=cmd, ok=True, elapsed_ms=1.0)]

    assert store.record_success("Open Daily Report", ok_res) is not None
    assert store.match("open daily report") is None

    assert store.record_success("open daily report", ok_res) is not None
    matched = store.match("Open  Daily   Report")
    assert matched is not None
    assert matched.actions == ["click 100 200"]
    assert matched.success_count == 2

    # Reload from disk
    reloaded = MacroStore(tmp_path / "macros.json", min_success_count=2)
    assert reloaded.match("open daily report") is not None

    # Demote after repeated failures
    reloaded.record_failure(matched.goal_key)
    reloaded.record_failure(matched.goal_key)
    reloaded.record_failure(matched.goal_key)
    assert reloaded.match("open daily report") is None


def test_runtime_replays_ready_macro_without_calling_llm(tmp_path) -> None:
    executed: list[str] = []

    async def exec_cb(cmd, frame):
        executed.append(cmd.raw)
        return ActionResult(command=cmd, ok=True, simulated=True)

    llm = _NoCallLLM()
    rt = SkyDiveRuntime(
        AppConfig(vad=VADConfig(backend="energy")),
        llm=llm,
        asr=_MockASR(),
        executor=CallbackExecutor(exec_cb),
        history=HistoryStore(tmp_path, session_id="macro-replay"),
    )
    cmd = ActionCommand(verb="click", args={"x": 320, "y": 240}, raw="click 320 240")
    ok_res = [ActionResult(command=cmd, ok=True, elapsed_ms=1.0)]
    rt.macro_store.record_success("打开日报", ok_res)
    rt.macro_store.record_success("打开日报", ok_res)

    res = asyncio.run(rt.submit_text("打开日报", wait=True))
    assert res["status"] == "completed"
    assert res.get("replayed_macro") is True
    assert executed == ["click 320 240"]
    assert llm.calls == 0


def test_trajectory_store_persists_and_loads_latent_transitions(tmp_path) -> None:
    tstore = TrajectoryStore(tmp_path / "traj", max_samples=20)
    z_pre = np.ones(384, dtype=np.float32) * 0.25
    z_post = np.ones(384, dtype=np.float32) * 0.75

    sid = tstore.record_transition(
        goal="click send",
        step=1,
        action_raw="click 1200 700",
        ok=True,
        pre_vec=z_pre,
        post_vec=z_post,
        effective_distance=0.42,
        backend="dinov2_onnx:CPUExecutionProvider",
    )
    assert sid is not None

    rows = tstore.load_dataset()
    assert len(rows) == 1
    assert rows[0]["action"] == "click 1200 700"
    assert rows[0]["z_pre"].shape == (384,)
    assert rows[0]["z_post"].shape == (384,)
    assert np.allclose(rows[0]["z_pre"], z_pre, atol=1e-3)
