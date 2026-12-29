"""Small supervised probe on the four audited runs, evaluated leave-one-software-out.

This is a diagnostic; it is never loaded by yu-control. Inputs contain only generic
change signals and action type, deliberately NO app id, NO expected_state and NO gold.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
RUNS = {
    "calculator": ROOT / "pilot/runs/calc-pilot-20261229-01",
    "paint": ROOT / "data/runs/paint-standard-20261229-05",
    "charmap": ROOT / "data/runs/charmap-standard-20261229-01",
    "winrar": ROOT / "data/runs/winrar-selection-20261229-01",
}
LABELS = ["success", "no_effect", "unexpected"]
L2I = {l: i for i, l in enumerate(LABELS)}


def load_all() -> list[dict[str, Any]]:
    rows = []
    for app, run in RUNS.items():
        for line in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line); r["_app"] = app
                rows.append(r)
    return rows


def features(rows: list[dict[str, Any]], action_onehot: bool) -> tuple[np.ndarray, list[str]]:
    action_types = sorted({r["action"].get("type", "") if isinstance(r["action"], dict) else str(type(r["action"])) for r in rows}) if action_onehot else []
    out = []
    names = []
    for i, r in enumerate(rows):
        s = r["signals"]
        meta = r.get("capture_meta", {})
        pm = float(s["pixel_mean_abs"]); f10 = float(s["pixel_frac_gt10"]); f30 = float(s["pixel_frac_gt30"])
        cp = float(s.get("pixel_changed_pixels", 0.0)); tot = float(s.get("pixel_total_pixels", 1.0))
        feats = [pm, f10, f30, float(s.get("pixel_p99", 0.0)) / 255.0, float(s.get("pixel_max", 0.0)) / 255.0,
                 cp / max(tot, 1.0), float(np.log1p(pm)), float(np.log1p(f10 * 1000.0)), float(np.log1p(cp)),
                 float(bool(s.get("uia_changed_any", False))), float(min(s.get("uia_entries_removed", 0), 50)) / 50.0,
                 float(min(s.get("uia_entries_added", 0), 50)) / 50.0, float(s.get("uia_nodes_before", 0)) / 100.0,
                 float(s.get("uia_nodes_after", 0)) / 100.0]
        if not names:
            names = ["pixel_mean_abs", "frac_gt10", "frac_gt30", "p99", "pixel_max_norm", "frac_changed", "log_mean", "log_frac10", "log_changed", "uia_changed", "uia_removed", "uia_added", "nodes_before", "nodes_after"]
        if action_onehot:
            a = r["action"].get("type", "") if isinstance(r["action"], dict) else str(type(r["action"]))
            feats += [1.0 if a == t else 0.0 for t in action_types]
        out.append(feats)
    names2 = names + ([f"action={t}" for t in action_types] if action_onehot else [])
    return np.asarray(out, dtype=np.float32), names2


def train_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.set_num_threads(2)
    mu = Xtr.mean(axis=0); sd = Xtr.std(axis=0); sd[sd < 1e-6] = 1.0
    x = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); y = torch.tensor(ytr, dtype=torch.long)
    counts = np.bincount(ytr, minlength=3).astype(np.float32)
    w = torch.tensor(counts.sum() / (counts * 3.0), dtype=torch.float32)
    model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Linear(16, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=0.001)
    lossfn = nn.CrossEntropyLoss(weight=w)
    model.train()
    for _ in range(500):
        opt.zero_grad(); loss = lossfn(model(x), y); loss.backward(); opt.step()
    model.eval()
    xt = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        return model(xt).argmax(dim=1).numpy()


def summarize(y: list[str], p: list[str]) -> dict[str, Any]:
    c = Counter(y)
    out: dict[str, Any] = {"n": len(y), "gold_counts": dict(c), "accuracy": sum(a == b for a, b in zip(y, p)) / len(y),
                           "confusion_gold_to_pred": {}}
    cf = Counter((a, b) for a, b in zip(y, p))
    out["confusion_gold_to_pred"] = {f"{a}->{b}": n for (a, b), n in sorted(cf.items())}
    for g in LABELS:
        idx = [i for i, a in enumerate(y) if a == g]
        if idx:
            out[f"recall_{g}"] = sum(p[i] == g for i in idx) / len(idx)
    out["success_recall"] = out.get("recall_success", 0.0)
    out["unexpected_false_accept_as_success"] = sum(p[i] == "success" for i, a in enumerate(y) if a == "unexpected") / max(1, c["unexpected"])
    out["no_effect_false_positive_as_success"] = sum(p[i] == "success" for i, a in enumerate(y) if a == "no_effect") / max(1, c["no_effect"])
    return out


def main() -> None:
    rows = load_all()
    y = [r["gold_label"] for r in rows]
    yidx = np.asarray([L2I[v] for v in y])
    report: dict[str, Any] = {"schema": "loso-outcome-probe-v1", "n": len(rows), "apps": list(RUNS), "labels": LABELS,
                              "dataset": "4 audited runs; features contain NO app id, NO expected_state, NO gold",
                              "model": "2-layer MLP 16 hidden ReLU, weighted CE, full-batch Adam lr0.02 wd0.001, 500 steps; z-score fit on train only",
                              "seeds": [0, 1, 2, 3, 4], "variants": {}, "deployment": "diagnostic only; never loaded by yu-control"}
    for variant, onehot in [("signal_only", False), ("signal_plus_action_type", True)]:
        X, names = features(rows, onehot)
        vres: dict[str, Any] = {"n_features": len(names), "feature_names": names, "folds": {}}
        all_preds: dict[int, list[list[str]]] = defaultdict(list)
        for app in RUNS:
            te = [i for i, r in enumerate(rows) if r["_app"] == app]
            tr = [i for i, r in enumerate(rows) if r["_app"] != app]
            folds = {}
            for seed in report["seeds"]:
                pred = train_predict(X[tr], yidx[tr], X[te], seed)
                pl = [LABELS[k] for k in pred.tolist()]
                folds[str(seed)] = summarize([y[i] for i in te], pl)
                all_preds[seed].append(pl)
            accs = [folds[str(s)]["accuracy"] for s in report["seeds"]]
            vres["folds"][app] = {"n": len(te), "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
                                  "per_seed": folds}
        # Out-of-fold (unseen software) predictions aggregated over all rows for each seed.
        agg_seeds = []
        for seed in report["seeds"]:
            pred_by_row = [None] * len(rows)
            for app, pl in zip(RUNS, all_preds[seed]):
                idx = [i for i, r in enumerate(rows) if r["_app"] == app]
                for i, p in zip(idx, pl):
                    pred_by_row[i] = p
            agg_seeds.append(summarize(y, pred_by_row))
        keys = ["accuracy", "success_recall", "recall_no_effect", "recall_unexpected", "unexpected_false_accept_as_success", "no_effect_false_positive_as_success"]
        vres["out_of_fold"] = {"per_seed": agg_seeds, **{f"{k}_mean": float(np.mean([a.get(k, 0.0) for a in agg_seeds])) for k in keys},
                                f"accuracy_std": float(np.std([a["accuracy"] for a in agg_seeds]))}
        report["variants"][variant] = vres
    # Baselines for context: always-success and always-majority (same thing here).
    report["always_success_reference"] = summarize(y, ["success"] * len(y))
    (ROOT / "pilot" / "LOSO-PROBE.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 小型结果判别探针：留一软件测试（仅诊断，不部署）", "",
             f"数据：四软件 {len(rows)} 步。模型：小型MLP（16隐藏，加权交叉熵，5个随机种子）。特征是通用像素/UIA变化信号，**无软件ID、无expected_state、无标签**；标准化只在训练折拟合。", ""]
    for variant, v in report["variants"].items():
        o = v["out_of_fold"]
        lines += [f"## {variant}（{v['n_features']}维）", "", f"- 留一软件 out-of-fold accuracy = **{o['accuracy_mean']:.3f} ± {o['accuracy_std']:.3f}**（5 seeds）",
                  f"- success recall = {o['success_recall_mean']:.3f}；no_effect recall = {o['recall_no_effect_mean']:.3f}；unexpected recall = {o['recall_unexpected_mean']:.3f}",
                  f"- unexpected 被误当 success = {o['unexpected_false_accept_as_success_mean']:.3f}；no_effect 被误当 success = {o['no_effect_false_positive_as_success_mean']:.3f}", "",
                  "| 留出软件 | n | accuracy均值 | std | success recall | unexpected→success |", "|---|---:|---:|---:|---:|---:|"]
        for app, f in v["folds"].items():
            sr = float(np.mean([x["success_recall"] for x in f["per_seed"].values()]))
            uf = float(np.mean([x["unexpected_false_accept_as_success"] for x in f["per_seed"].values()]))
            lines.append(f"| {app} | {f['n']} | {f['accuracy_mean']:.3f} | {f['accuracy_std']:.3f} | {sr:.3f} | {uf:.3f} |")
        lines.append("")
    a = report["always_success_reference"]
    lines += ["## 参考", "", f"- 永远猜 success：accuracy={a['accuracy']:.3f}，success recall={a['success_recall']:.3f}，unexpected误当success={a['unexpected_false_accept_as_success']:.3f}，no_effect误当success={a['no_effect_false_positive_as_success']:.3f}。",
              "", "## 结论", "", "若留一软件的效果没有超过/接近永远猜 success，且 unexpected 误收没有实质下降，则这种通用变化信号探针未通过未见软件测试；不得加载进 yu-control，也不得据此做重试。下一步需动作条件化的预期状态对照与更多独立软件数据。", ""]
    (ROOT / "pilot" / "LOSO-PROBE.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
