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
def test_runtime_records_per_step_real_gui_trajectories_and_filters_non_gui(tmp_path) -> None:
    import io
    from PIL import Image
    from skydive_agent.config import AgentConfig, ContextConfig
    from skydive_agent.types import ScreenFrame

    def _jpg(color: tuple[int, int, int]) -> bytes:
        im = Image.new("RGB", (320, 180), color)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    colors = [(20, 40, 180), (40, 180, 60), (200, 140, 30), (140, 40, 200)]
    seq = {"n": 0}

    def _frame_prov(_s: int) -> ScreenFrame:
        c = colors[seq["n"] % len(colors)]
        seq["n"] += 1
        return ScreenFrame(jpeg_bytes=_jpg(c), width=320, height=180, seq=seq["n"])

    class _FastFirstLLM:
        def __init__(self) -> None:
            self.step = 0
            self.last_usage = {}
            self.last_ttft_ms = 5.0

        async def stream_fast_action(self, messages):
            self.step += 1
            if self.step == 1:
                yield "click 120 80\n"
            elif self.step == 2:
                yield "look\n"
            elif self.step == 3:
                yield 'type "hello"\ndone "all set"\n'
            else:
                yield 'done "ok"\n'

        async def reflect_low_thinking(self, messages):
            raise AssertionError("fast_first should not invoke reflector on clean done")

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        context=ContextConfig(runs_dir=str(tmp_path / "runs"), persistent_desktop_memory=False),
        agent=AgentConfig(
            dry_run=True,
            auto_capture_screen=True,
            reflect_mode="fast_first",
            latent_verify_enabled=True,
            trajectory_collect_enabled=True,
            trajectory_dir=str(tmp_path / "trajectories"),
            macro_replay_enabled=False,
        ),
    )
    async def _exec_ok(cmd, _f):
        return ActionResult(command=cmd, ok=True, simulated=True)

    rt = SkyDiveRuntime(
        cfg,
        llm=_FastFirstLLM(),
        asr=_MockASR(),
        executor=CallbackExecutor(_exec_ok),
        history=HistoryStore(tmp_path / "runs", session_id="traj-per-step"),
        frame_provider=_frame_prov,
        fresh_frame_provider=_frame_prov,
    )
    # Force structural fallback so test never depends on external dinov2_small.onnx
    rt.latent_verifier.model_path = tmp_path / "missing_dinov2.onnx"

    res = asyncio.run(rt.submit_text("点击按钮并输入 hello", wait=True))
    assert res["status"] == "completed"

    rows = rt.trajectory_store.load_dataset()
    actions = [r["action"] for r in rows]
    # Both real GUI steps recorded even though reflector never ran; `look` and `done` strictly filtered out!
    assert actions == ["click 120 80", 'type "hello"'], f"unexpected recorded trajectory actions: {actions}"
    asyncio.run(rt.aclose())


def test_mine_desktop_trajectories_extracts_filters_and_deduplicates(tmp_path) -> None:
    import importlib.util
    import io
    import json
    from pathlib import Path
    from PIL import Image

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "mine_desktop_trajectories.py"
    spec = importlib.util.spec_from_file_location("mine_desktop_trajectories", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    sess = tmp_path / "runs" / "desktop"
    frames = sess / "frames"
    frames.mkdir(parents=True)

    def _save_jpg(name: str, color: tuple[int, int, int]) -> str:
        im = Image.new("RGB", (320, 180), color)
        im.save(frames / name, format="JPEG", quality=85)
        return f"frames/{name}"

    f1 = _save_jpg("f1.jpg", (10, 20, 200))
    f2 = _save_jpg("f2.jpg", (20, 200, 30))
    f3 = _save_jpg("f3.jpg", (200, 30, 20))

    events = [
        {"idx": 1, "event_id": "e1", "ts": 100.0, "kind": "user_input", "text": "测试挖矿"},
        {"idx": 2, "event_id": "e2", "ts": 100.1, "kind": "screenshot", "file": f1, "width": 320, "height": 180},
        {
            "idx": 3, "event_id": "e3", "ts": 101.0, "kind": "fast_action", "step": 1,
            "results": [{"verb": "click", "raw": "click 100 80", "args": {"x": 100, "y": 80}, "ok": True}],
        },
        {"idx": 4, "event_id": "e4", "ts": 101.5, "kind": "screenshot", "file": f2, "width": 320, "height": 180},
        {
            "idx": 5, "event_id": "e5", "ts": 102.0, "kind": "fast_action", "step": 2,
            "results": [
                {"verb": "say", "raw": 'say "hi"', "args": {"text": "hi"}, "ok": True},
                {"verb": "done", "raw": 'done "ok"', "args": {"text": "ok"}, "ok": True},
            ],
        },
        {
            "idx": 6, "event_id": "e6", "ts": 103.0, "kind": "fast_action", "step": 3,
            "results": [{"verb": "hotkey", "raw": "hotkey ctrl+s", "args": {"keys": ["ctrl", "s"]}, "ok": True}],
        },
        {"idx": 7, "event_id": "e7", "ts": 103.4, "kind": "screenshot", "file": f3, "width": 320, "height": 180},
    ]
    (sess / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    out_dir = tmp_path / "traj_out"
    # Seed one legacy non-GUI record to verify --clean-non-gui purges it
    tstore = TrajectoryStore(out_dir)
    tstore.record_transition(
        goal="legacy", step=1, action_raw='done "noise"', ok=True,
        pre_vec=np.ones(16, dtype=np.float32), post_vec=np.ones(16, dtype=np.float32),
        effective_distance=0.0, backend="test",
    )

    rep1 = mod.mine_trajectories(
        runs_root=tmp_path / "runs",
        sources=["desktop"],
        out_dir=out_dir,
        clean_non_gui=True,
        require_dinov2=False,
    )
    assert rep1["cleaned_legacy_non_gui"] == 1
    assert rep1["discovered_pairs"] == 2
    assert rep1["newly_mined"] == 2
    assert set(rep1["mined_verbs"].keys()) == {"click", "hotkey"}

    # Second run must be 100% idempotent
    rep2 = mod.mine_trajectories(
        runs_root=tmp_path / "runs",
        sources=["desktop"],
        out_dir=out_dir,
        require_dinov2=False,
    )
    assert rep2["newly_mined"] == 0
    assert rep2["skipped_existing"] == 2
