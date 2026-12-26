"""Lightweight Action-Conditioned Latent Predictor (mini JEPA world model on DINOv2-small features)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from ..actions.parser import parse_action_line

ACTION_VEC_DIM = 16
_VERB_SLOTS = (
    "click",
    "double_click",
    "right_click",
    "move",
    "drag",
    "type",
    "press",
    "hotkey",
    "scroll",
)
_DEFAULT_PREDICTOR_PATH = Path.home() / ".yu-control" / "models" / "latent_predictor.onnx"


@dataclass(frozen=True)
class LatentPrediction:
    z_pred: np.ndarray
    expected_delta: float
    elapsed_ms: float


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / max(norm, 1e-8)


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na = _l2_normalize(a)
    nb = _l2_normalize(b)
    return float(max(0.0, min(2.0, 1.0 - float(np.dot(na, nb)))))


def encode_action_vector(
    action_raw: str,
    *,
    frame_w: float = 1920.0,
    frame_h: float = 1080.0,
) -> np.ndarray:
    """Encode an action command string into a fixed 16-dim normalized float32 vector."""
    vec = np.zeros(ACTION_VEC_DIM, dtype=np.float32)
    cmd = parse_action_line(action_raw or "")
    if cmd is None:
        vec[9] = 1.0
        return vec

    verb = cmd.verb.strip().lower()
    if verb in _VERB_SLOTS:
        vec[_VERB_SLOTS.index(verb)] = 1.0
    else:
        vec[9] = 1.0

    args = cmd.args
    if "x" in args and "y" in args:
        try:
            x = float(args["x"])
            y = float(args["y"])
            vec[10] = float(np.clip(x / max(1.0, frame_w) if x > 1.0 else x, 0.0, 1.0))
            vec[11] = float(np.clip(y / max(1.0, frame_h) if y > 1.0 else y, 0.0, 1.0))
        except (TypeError, ValueError):
            pass

    if "dx" in args or "dy" in args:
        try:
            vec[12] = float(np.clip(float(args.get("dx", 0.0)) / 500.0, -1.0, 1.0))
            vec[13] = float(np.clip(float(args.get("dy", 0.0)) / 500.0, -1.0, 1.0))
        except (TypeError, ValueError):
            pass

    if "text" in args:
        text = str(args.get("text") or "")
        vec[14] = float(min(1.0, len(text) / 64.0))

    if verb == "hotkey":
        vec[15] = 1.0

    return vec


class ActionLatentPredictor:
    """Runs CPU ONNX inference for 1-step lookahead and post-action surprise scoring."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        env_path = os.environ.get("YU_LATENT_PREDICTOR_ONNX", "").strip()
        self.model_path = (
            Path(model_path)
            if model_path
            else (Path(env_path) if env_path else _DEFAULT_PREDICTOR_PATH)
        )
        self._session: Any = None
        self._input_names: tuple[str, str] = ("z_pre", "action_vec")

    @property
    def is_available(self) -> bool:
        return self.model_path.is_file()

    def _ensure_session(self) -> Any | None:
        if self._session is not None:
            return self._session
        if not self.model_path.is_file():
            return None
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inputs = sess.get_inputs()
            if len(inputs) >= 2:
                self._input_names = (inputs[0].name, inputs[1].name)
            self._session = sess
            return sess
        except Exception:
            return None

    def unload(self) -> None:
        self._session = None

    def predict_next(
        self,
        z_pre: np.ndarray,
        action_raw: str,
        *,
        frame_w: float = 1920.0,
        frame_h: float = 1080.0,
    ) -> LatentPrediction | None:
        sess = self._ensure_session()
        if sess is None:
            return None
        t0 = time.perf_counter()
        z_in = _l2_normalize(z_pre).reshape(1, -1)
        a_in = encode_action_vector(action_raw, frame_w=frame_w, frame_h=frame_h).reshape(1, -1)
        out = sess.run(None, {self._input_names[0]: z_in, self._input_names[1]: a_in})
        z_pred = _l2_normalize(out[0])
        expected_delta = _cosine_distance(z_in, z_pred)
        return LatentPrediction(
            z_pred=z_pred,
            expected_delta=round(expected_delta, 4),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def compute_surprise(
        self,
        z_pre: np.ndarray,
        action_raw: str,
        z_actual: np.ndarray,
        *,
        frame_w: float = 1920.0,
        frame_h: float = 1080.0,
    ) -> float | None:
        pred = self.predict_next(z_pre, action_raw, frame_w=frame_w, frame_h=frame_h)
        if pred is None:
            return None
        return round(_cosine_distance(pred.z_pred, z_actual), 4)


def train_and_export_predictor(
    dataset: list[dict[str, Any]],
    output_path: str | Path,
    *,
    epochs: int = 40,
    lr: float = 1e-3,
    hidden_dim: int = 256,
) -> dict[str, Any]:
    """Train residual MLP world model on (z_pre, action, z_post) trajectories and export ONNX."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not dataset:
        raise ValueError("Trajectory dataset is empty")

    z_pre_arr = np.stack([_l2_normalize(r["z_pre"]) for r in dataset], axis=0).astype(np.float32)
    z_post_arr = np.stack([_l2_normalize(r["z_post"]) for r in dataset], axis=0).astype(np.float32)
    act_arr = np.stack([encode_action_vector(str(r.get("action") or "")) for r in dataset], axis=0).astype(np.float32)
    embed_dim = int(z_pre_arr.shape[1])

    class _ResidualLatentPredictor(nn.Module):
        def __init__(self, d_emb: int, d_act: int, d_hid: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_emb + d_act, d_hid),
                nn.GELU(),
                nn.Linear(d_hid, d_emb),
            )

        def forward(self, z_pre: torch.Tensor, action_vec: torch.Tensor) -> torch.Tensor:
            delta = self.net(torch.cat([z_pre, action_vec], dim=-1))
            return F.normalize(z_pre + delta, p=2, dim=-1)

    model = _ResidualLatentPredictor(embed_dim, ACTION_VEC_DIM, hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t_pre = torch.from_numpy(z_pre_arr)
    t_act = torch.from_numpy(act_arr)
    t_post = torch.from_numpy(z_post_arr)

    final_loss = 0.0
    model.train()
    for _ in range(max(1, int(epochs))):
        opt.zero_grad()
        pred = model(t_pre, t_act)
        loss = (1.0 - (pred * t_post).sum(dim=-1)).mean()
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    model.eval()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy_z = torch.zeros(1, embed_dim, dtype=torch.float32)
    dummy_a = torch.zeros(1, ACTION_VEC_DIM, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy_z, dummy_a),
        str(out),
        input_names=["z_pre", "action_vec"],
        output_names=["z_pred"],
        dynamic_axes={
            "z_pre": {0: "batch"},
            "action_vec": {0: "batch"},
            "z_pred": {0: "batch"},
        },
        opset_version=17,
    )
    return {
        "samples": len(dataset),
        "embed_dim": embed_dim,
        "final_loss": round(final_loss, 5),
        "output_path": str(out),
        "size_kb": round(out.stat().st_size / 1024.0, 1),
    }
