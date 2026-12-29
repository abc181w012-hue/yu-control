from __future__ import annotations

"""
Project Jingling (鲸灵计划) End-to-End Verification Suite:
  P1: Native Rust MCP protocol loopback (initialize instructions, 12/12 tool titles & annotations, live observe/verify)
  P2: Balanced group-weighted vs unweighted SupervisedResidualMLP comparison on 2,965 real trajectories
  P3: Local 3x3 DINOv2 focus-patch extraction/persistence + G4 live Reflector gate triage (normal / anomalous / OOD)
"""

import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from skydive_agent.agent.latent_predictor import ActionLatentPredictor
from skydive_agent.agent.latent_verifier import LatentStateVerifier
from skydive_agent.context.trajectory_store import TrajectoryStore

REPO = Path(r"D:\12286\Documents\freefall-windows")
EXE = REPO / "windows" / "yu-island" / "target" / "release" / "yu-island.exe"


def _make_ui_frame(btn_active: bool, popup_error: bool = False) -> bytes:
    img = Image.new("RGB", (640, 360), (18, 22, 34))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 620, 64], fill=(28, 34, 52))
    # Target button at normalized center (~0.50, 0.50)
    btn_color = (52, 211, 153) if btn_active else (56, 189, 248)
    draw.rectangle([250, 145, 390, 215], fill=btn_color, outline=(248, 250, 252), width=3)
    if popup_error:
        # Unexpected modal dialog covering most of screen
        draw.rectangle([80, 50, 560, 310], fill=(127, 29, 29), outline=(251, 113, 133), width=5)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def verify_p1_native_mcp() -> dict:
    assert EXE.is_file(), f"Missing release binary: {EXE}"
    proc = subprocess.Popen(
        [str(EXE), "--mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdin and proc.stdout

    def rpc(msg: dict) -> dict:
        proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, "MCP server closed stdout unexpectedly"
        return json.loads(line)

    try:
        init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        res = init["result"]
        instr = res.get("instructions", "")
        assert len(instr) >= 800, f"instructions too short: {len(instr)}"
        assert res["serverInfo"].get("title") == "yu-control Desktop"

        tl = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = tl["result"]["tools"]
        assert len(tools) == 13
        titles_ok = sum(1 for t in tools if t.get("title"))
        ann_ok = sum(1 for t in tools if isinstance(t.get("annotations"), dict))
        assert titles_ok == 13 and ann_ok == 13

        t0 = time.perf_counter()
        obs = rpc({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "desktop_observe", "arguments": {"include_image": False}},
        })
        obs_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        assert not obs["result"].get("isError"), f"desktop_observe failed: {obs}"
        obs_sc = obs["result"].get("structuredContent") or {}
        assert "deduped_ocr_count" in obs_sc, "Missing structuredContent.deduped_ocr_count"

        atomic = rpc({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "desktop_act_and_verify", "arguments": {"command": "click 640 360", "dry_run": True}},
        })
        atomic_sc = atomic["result"].get("structuredContent") or {}
        assert atomic_sc.get("verdict") == "dry_run_ok"

        ver = rpc({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "desktop_verify_latent", "arguments": {"action": "click 640 360"}},
        })
        ver_txt = ver["result"]["content"][0]["text"]
        ver_json = json.loads(ver_txt)
        return {
            "instructions_bytes": len(instr.encode("utf-8")),
            "tools_count": len(tools),
            "titles_ok": titles_ok,
            "annotations_ok": ann_ok,
            "live_observe_ms": obs_ms,
            "deduped_ocr_count": obs_sc.get("deduped_ocr_count"),
            "atomic_dry_verdict": atomic_sc.get("verdict"),
            "live_jepa_surprise": ver_json.get("jepa_surprise"),
            "live_jepa_anomalous": ver_json.get("jepa_anomalous"),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


def verify_p2_balanced_groups() -> dict:
    from scripts.train_jepa_world_model import train_jepa_v2

    store = TrajectoryStore()
    rows = store.load_dataset(limit=20000)
    rows = [r for r in rows if np.asarray(r["z_pre"]).shape == (384,) and np.asarray(r["z_post"]).shape == (384,)]
    with tempfile.TemporaryDirectory() as td:
        p_unw = Path(td) / "unweighted.onnx"
        p_bal = Path(td) / "balanced.onnx"
        rep_unw = train_jepa_v2(rows, p_unw, epochs=1200, hidden_dim=512, arch="residual_mlp", balanced_groups=False)
        rep_bal = train_jepa_v2(rows, p_bal, epochs=1200, hidden_dim=512, arch="residual_mlp", balanced_groups=True)
    return {
        "total_real_384": len(rows),
        "group_count": rep_bal["group_count"],
        "unweighted_val": rep_unw["val_normal_surprise"],
        "unweighted_margin": rep_unw["separation_margin"],
        "balanced_val": rep_bal["val_normal_surprise"],
        "balanced_margin": rep_bal["separation_margin"],
    }


def verify_p3_patch_and_g4() -> dict:
    verifier = LatentStateVerifier(change_threshold=0.06)
    f_pre = _make_ui_frame(btn_active=False, popup_error=False)
    f_btn_ok = _make_ui_frame(btn_active=True, popup_error=False)
    f_popup = _make_ui_frame(btn_active=False, popup_error=True)

    # 1. Localized button toggle (unseen layout)
    d_ok, z0, z1 = verifier.compare_frames_with_embeddings(f_pre, f_btn_ok, focus_norm_xy=(0.5, 0.5))
    pair_ok = verifier.last_focus_patch_pair
    assert pair_ok is not None and pair_ok[0].shape == (384,) and pair_ok[1].shape == (384,)

    # Persist local patch vectors into TrajectoryStore and verify roundtrip
    with tempfile.TemporaryDirectory() as td:
        ts = TrajectoryStore(Path(td) / "traj")
        sid = ts.record_transition(
            goal="jingling_g2_patch_test",
            step=1,
            action_raw="click 320 180",
            ok=True,
            pre_vec=z0,
            post_vec=z1,
            effective_distance=d_ok.effective_distance,
            backend=d_ok.backend,
            pre_patch_vec=pair_ok[0],
            post_patch_vec=pair_ok[1],
        )
        loaded = ts.load_dataset()
        assert sid is not None and len(loaded) == 1
        assert "z_patch_pre" in loaded[0] and loaded[0]["z_patch_pre"].shape == (384,)

    # 2. Unexpected error popup (true anomaly)
    d_err, z0_e, z1_e = verifier.compare_frames_with_embeddings(f_pre, f_popup, focus_norm_xy=(0.5, 0.5))
    pred = ActionLatentPredictor()
    s_ok = pred.compute_surprise(z0, "click 320 180", z1, frame_w=640.0, frame_h=360.0) if pred.is_available else None
    s_err = pred.compute_surprise(z0_e, "click 320 180", z1_e, frame_w=640.0, frame_h=360.0) if pred.is_available else None

    # 3. G4 OOD guard decision check: localized button toggle vs unexpected full-screen popup
    ood_suppressed = (
        d_ok.local_distance is not None
        and d_ok.local_distance >= 0.012
        and d_ok.local_distance >= d_ok.global_distance * 3.0
        and d_ok.global_distance < 0.03
    )
    popup_triggers_reflector = (
        s_err is not None
        and s_err > 0.03
        and not (
            d_err.local_distance is not None
            and d_err.local_distance >= 0.012
            and d_err.local_distance >= d_err.global_distance * 3.0
            and d_err.global_distance < 0.03
        )
    )
    return {
        "backend": d_ok.backend,
        "patch_roundtrip_dim": int(loaded[0]["z_patch_pre"].shape[0]),
        "local_btn_global_dist": d_ok.global_distance,
        "local_btn_patch_dist": d_ok.local_distance,
        "local_btn_surprise": s_ok,
        "local_btn_ood_suppressed": ood_suppressed,
        "popup_global_dist": d_err.global_distance,
        "popup_patch_dist": d_err.local_distance,
        "popup_surprise": s_err,
        "popup_triggers_reflector": popup_triggers_reflector,
    }


def main() -> None:
    sys.path.insert(0, str(REPO))
    report = {
        "p1_native_mcp": verify_p1_native_mcp(),
        "p2_balanced_groups": verify_p2_balanced_groups(),
        "p3_patch_and_g4": verify_p3_patch_and_g4(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
