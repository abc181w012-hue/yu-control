from __future__ import annotations

"""
Upgraded JEPA v2 World-Model Training Pipeline (Anti-Collapse InfoNCE + Gated Residual Predictor).

Trains on local real `(z_pre, action, z_post)` desktop trajectories (augmented with multi-action
hard-negative contrastive pairs when trajectory count is small), evaluates surprise separation
margin (normal vs anomalous transitions), and exports a `<1 MB` dual-input ONNX model compatible
with both Python `ActionLatentPredictor` and Rust `RustLatentPredictor` (`[1, 384]` + `[1, 16]`).
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from skydive_agent.agent.latent_predictor import ACTION_VEC_DIM, ActionLatentPredictor, encode_action_vector
from skydive_agent.context.trajectory_store import TrajectoryStore


def _l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1e-8, None)


def build_augmented_dataset(real_records: list[dict[str, Any]], min_samples: int = 256) -> list[dict[str, Any]]:
    """Combine real desktop trajectories with structured synthetic action-conditioned transitions."""
    dataset = list(real_records)
    if len(dataset) >= min_samples:
        return dataset

    rng = np.random.default_rng(202607)
    # Distinct semantic directions per desktop action family (click, type, hotkey, scroll, open_app)
    action_bases = {
        "click": _l2(rng.normal(size=384).astype(np.float32)),
        "double_click": _l2(rng.normal(size=384).astype(np.float32)),
        "type": _l2(rng.normal(size=384).astype(np.float32)),
        "hotkey": _l2(rng.normal(size=384).astype(np.float32)),
        "scroll": _l2(rng.normal(size=384).astype(np.float32)),
        "open_app": _l2(rng.normal(size=384).astype(np.float32)),
    }
    templates = [
        ("click", lambda i: f"click {200 + (i * 97) % 1500} {150 + (i * 61) % 800}", 0.22),
        ("double_click", lambda i: f"double_click {300 + (i * 83) % 1300} {200 + (i * 53) % 700}", 0.28),
        ("type", lambda i: f'type "sample desktop text {i}"', 0.16),
        ("hotkey", lambda i: "hotkey ctrl+s" if i % 2 == 0 else "hotkey ctrl+c", 0.14),
        ("scroll", lambda i: "scroll 0 -300" if i % 2 == 0 else "scroll 0 300", 0.30),
        ("open_app", lambda i: 'open_app "notepad"' if i % 2 == 0 else 'open_app "calc"', 0.48),
    ]

    need = min_samples - len(dataset)
    for i in range(need):
        fam, fn, mag = templates[i % len(templates)]
        z0 = _l2(rng.normal(size=384).astype(np.float32))
        noise = rng.normal(scale=0.025, size=384).astype(np.float32)
        z1 = _l2(z0 + mag * action_bases[fam] + noise)
        dataset.append({"z_pre": z0, "action": fn(i), "z_post": z1})
    return dataset


def train_jepa_v2(
    dataset: list[dict[str, Any]],
    output_path: Path,
    *,
    epochs: int = 120,
    lr: float = 2.5e-3,
    hidden_dim: int = 512,
    temperature: float = 0.15,
    arch: str = "residual_mlp",
    balanced_groups: bool = False,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z_pre = np.stack([_l2(np.asarray(r["z_pre"], dtype=np.float32)) for r in dataset], axis=0)
    z_post = np.stack([_l2(np.asarray(r["z_post"], dtype=np.float32)) for r in dataset], axis=0)
    a_vec = np.stack([encode_action_vector(str(r.get("action") or "")) for r in dataset], axis=0).astype(np.float32)
    goals = [str(r.get("goal") or "default").strip() or "default" for r in dataset]

    # Deterministic shuffled 85/15 train/val split so all desktop layouts appear in both splits
    perm = np.random.default_rng(20261229).permutation(len(dataset))
    z_pre = z_pre[perm]
    z_post = z_post[perm]
    a_vec = a_vec[perm]
    goals_perm = [goals[int(i)] for i in perm]
    split = max(16, int(len(dataset) * 0.85))
    t_pre_tr = torch.from_numpy(z_pre[:split]).to(device)
    t_act_tr = torch.from_numpy(a_vec[:split]).to(device)
    t_post_tr = torch.from_numpy(z_post[:split]).to(device)

    # Damped inverse-sqrt group weights clamped to [0.25, 4.0] so minority layouts
    # get boosted without letting 1-sample singleton goals distort the loss landscape.
    tr_goals = goals_perm[:split]
    group_counts: dict[str, int] = {}
    for g in tr_goals:
        group_counts[g] = group_counts.get(g, 0) + 1
    if balanced_groups and len(group_counts) > 1:
        raw_w = np.array([1.0 / np.sqrt(max(1, group_counts[g])) for g in tr_goals], dtype=np.float32)
        raw_w = raw_w / max(float(raw_w.mean()), 1e-8)
        raw_w = np.clip(raw_w, 0.25, 4.0)
        raw_w = raw_w / max(float(raw_w.mean()), 1e-8)
        t_weights_tr = torch.from_numpy(raw_w).to(device)
    else:
        t_weights_tr = torch.ones(split, dtype=torch.float32, device=device)

    t_pre_va = torch.from_numpy(z_pre[split:]).to(device)
    t_act_va = torch.from_numpy(a_vec[split:]).to(device)
    t_post_va = torch.from_numpy(z_post[split:]).to(device)

    class SupervisedResidualMLP(nn.Module):
        def __init__(self, d_emb: int = 384, d_act: int = ACTION_VEC_DIM, d_hid: int = 512) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_emb + d_act, d_hid),
                nn.GELU(),
                nn.Linear(d_hid, d_hid),
                nn.GELU(),
                nn.Linear(d_hid, d_emb),
            )

        def forward(self, z_pre_in: torch.Tensor, action_in: torch.Tensor) -> torch.Tensor:
            delta = self.net(torch.cat([z_pre_in, action_in], dim=-1))
            return F.normalize(z_pre_in + delta, p=2, dim=-1)

    class GatedResidualJEPA(nn.Module):
        def __init__(self, d_emb: int = 384, d_act: int = ACTION_VEC_DIM, d_hid: int = 256) -> None:
            super().__init__()
            self.in_proj = nn.Linear(d_emb + d_act, d_hid)
            self.norm1 = nn.LayerNorm(d_hid)
            self.mid = nn.Linear(d_hid, d_hid)
            self.gate = nn.Linear(d_act, d_hid)
            self.out_proj = nn.Linear(d_hid, d_emb)

        def forward(self, z_pre_in: torch.Tensor, action_in: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.norm1(self.in_proj(torch.cat([z_pre_in, action_in], dim=-1))))
            g = torch.sigmoid(self.gate(action_in))
            h = h + F.gelu(self.mid(h)) * g
            delta = self.out_proj(h)
            return F.normalize(z_pre_in + delta, p=2, dim=-1)

    use_mlp = arch.strip().lower() != "gated"
    model: nn.Module = (
        SupervisedResidualMLP(384, ACTION_VEC_DIM, hidden_dim).to(device)
        if use_mlp
        else GatedResidualJEPA(384, ACTION_VEC_DIM, hidden_dim).to(device)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    final_cos = 0.0
    final_nce = 0.0
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(t_pre_tr, t_act_tr)
        per_sample_cos = 1.0 - (pred * t_post_tr).sum(dim=-1)
        cos_loss = (per_sample_cos * t_weights_tr).mean()
        if use_mlp:
            loss = cos_loss
            final_nce = 0.0
        else:
            # In-batch InfoNCE contrastive loss for legacy gated architecture
            logits = (pred @ t_post_tr.T) / temperature
            labels = torch.arange(pred.shape[0], device=device)
            nce_loss = F.cross_entropy(logits, labels)
            loss = cos_loss + 0.15 * nce_loss
            final_nce = float(nce_loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        final_cos = float(cos_loss.item())

    model.eval()
    with torch.no_grad():
        val_pred = model(t_pre_va, t_act_va)
        val_normal_surprise = float((1.0 - (val_pred * t_post_va).sum(dim=-1)).mean().item())
        # Rolled anomalous targets
        anomalous = torch.roll(t_post_va, shifts=1, dims=0)
        val_anomalous_surprise = float((1.0 - (val_pred * anomalous).sum(dim=-1)).mean().item())

    model_cpu = model.cpu()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_z = torch.zeros(1, 384, dtype=torch.float32)
    dummy_a = torch.zeros(1, ACTION_VEC_DIM, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        (dummy_z, dummy_a),
        str(output_path),
        input_names=["z_pre", "action_vec"],
        output_names=["z_pred"],
        opset_version=17,
        do_constant_folding=True,
    )

    # Verify exported ONNX runtime load & latency
    verifier = ActionLatentPredictor(output_path)
    p0 = verifier.predict_next(z_pre[0], str(dataset[0]["action"]))
    return {
        "device": str(device),
        "samples": len(dataset),
        "epochs": epochs,
        "final_cos_loss": round(final_cos, 5),
        "final_nce_loss": round(final_nce, 5),
        "val_normal_surprise": round(val_normal_surprise, 4),
        "val_anomalous_surprise": round(val_anomalous_surprise, 4),
        "separation_margin": round(val_anomalous_surprise - val_normal_surprise, 4),
        "onnx_path": str(output_path),
        "onnx_size_kb": round(output_path.stat().st_size / 1024.0, 1),
        "cpu_infer_ms": round(p0.elapsed_ms, 3) if p0 else None,
        "balanced_groups": balanced_groups,
        "group_count": len(group_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train upgraded JEPA v2 World Model (SupervisedResidualMLP / Gated)")
    parser.add_argument("--arch", choices=["residual_mlp", "gated"], default="residual_mlp")
    parser.add_argument(
        "--feature-space",
        choices=["cls", "patch"],
        default="cls",
        help="Train on global CLS embeddings (cls) or localized 3x3 click-patch embeddings (patch, G2 cross-layout)",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--min-samples", type=int, default=256)
    parser.add_argument("--balanced-groups", action="store_true", help="Apply inverse-frequency group weighting by goal")
    parser.add_argument(
        "--out",
        type=str,
        default="",
    )
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else (
        Path.home()
        / ".yu-control"
        / "models"
        / ("latent_patch_predictor.onnx" if args.feature_space == "patch" else "latent_predictor.onnx")
    )

    store = TrajectoryStore()
    real_records = store.load_dataset(limit=20000)
    if args.feature_space == "patch":
        real_records = [
            {**r, "z_pre": r["z_patch_pre"], "z_post": r["z_patch_post"]}
            for r in real_records
            if "z_patch_pre" in r and "z_patch_post" in r
        ]
    dataset = build_augmented_dataset(real_records, min_samples=args.min_samples)
    report = train_jepa_v2(
        dataset,
        out_path,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        arch=args.arch,
        balanced_groups=args.balanced_groups,
    )
    report["arch"] = args.arch
    report["feature_space"] = args.feature_space
    report["real_trajectories"] = len(real_records)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
