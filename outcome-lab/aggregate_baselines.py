"""Cross-software report for the frozen B0-B4 baselines on all audited runs."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = [
    ("calculator", ROOT / "pilot/runs/calc-pilot-20261229-01"),
    ("paint", ROOT / "data/runs/paint-standard-20261229-05"),
    ("charmap", ROOT / "data/runs/charmap-standard-20261229-01"),
    ("winrar", ROOT / "data/runs/winrar-selection-20261229-01"),
]
BASELINES = ["B0_pixel_any_tiny", "B1_pixel_mean_gt_0.5", "B2_pixel_frac_gt10_gt_0.005", "B3_uia_changed", "B4_pixel_frac_or_uia"]
GOLD = ["success", "no_effect", "unexpected"]


def rank_auc(pos: list[float], neg: list[float]) -> float | None:
    """Mann-Whitney AUC with mid-ranks for ties."""
    if not pos or not neg:
        return None
    vals = np.asarray(pos + neg, dtype=float)
    ranks = np.empty(len(vals), dtype=float)
    order = np.argsort(vals, kind="mergesort")
    sv = vals[order]
    i = 0
    while i < len(sv):
        j = i + 1
        while j < len(sv) and sv[j] == sv[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def load(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(recs: list[dict[str, Any]], key: str) -> dict[str, Any]:
    c = Counter(r["gold_label"] for r in recs)
    tp = sum(r["gold_label"] == "success" and r["baseline_predictions"][key] for r in recs)
    n_fp = sum(r["gold_label"] == "no_effect" and r["baseline_predictions"][key] for r in recs)
    u_fp = sum(r["gold_label"] == "unexpected" and r["baseline_predictions"][key] for r in recs)
    correct_3 = tp + (c["no_effect"] - n_fp)
    return {"success_recall": [tp, c["success"]], "no_effect_false_positive": [n_fp, c["no_effect"]],
            "unexpected_false_accept": [u_fp, c["unexpected"]], "three_class_accuracy": correct_3 / len(recs) if recs else None}


def main() -> None:
    report: dict[str, Any] = {"schema": "outcome-baseline-cross-app-v1", "baseline_definitions": {
        "B0_pixel_any_tiny": "any nonzero RGB difference", "B1_pixel_mean_gt_0.5": "mean abs RGB diff > 0.5",
        "B2_pixel_frac_gt10_gt_0.005": "fraction of pixels with max-channel diff > 10 exceeds 0.005",
        "B3_uia_changed": "UIA visible-state signature changed", "B4_pixel_frac_or_uia": "B2 or B3"},
        "note": "Binary changed/not-changed rules; unexpected is always an error for three-class accuracy. No threshold was tuned on these runs.",
        "per_app": {}, "overall": {}, "separation": {}}
    allrecs: list[dict[str, Any]] = []
    for app, run in RUNS:
        recs = load(run)
        allrecs.extend({**r, "app": app} for r in recs)
        entry: dict[str, Any] = {"run": str(run.relative_to(ROOT)).replace("\\", "/"), "n": len(recs), "gold": dict(Counter(r["gold_label"] for r in recs)),
                                 "baselines": {b: metrics(recs, b) for b in BASELINES}}
        report["per_app"][app] = entry
    report["overall"] = {"n": len(allrecs), "gold": dict(Counter(r["gold_label"] for r in allrecs)),
                         "baselines": {b: metrics(allrecs, b) for b in BASELINES}}
    # AUC only asks whether a score separates success from a failure class; it ignores the action's expected state.
    for score_key in ["pixel_mean_abs", "pixel_frac_gt10"]:
        vals = {g: [float(r["signals"][score_key]) for r in allrecs if r["gold_label"] == g] for g in GOLD}
        report["separation"][score_key] = {
            "auc_success_vs_no_effect": rank_auc(vals["success"], vals["no_effect"]),
            "auc_success_vs_unexpected": rank_auc(vals["success"], vals["unexpected"]),
        }
    (ROOT / "BASELINE-ALL.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # Flat CSV for inspecting every step on the same columns.
    with (ROOT / "all_steps_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["app", "run_id", "step", "gold_label", "gold_source", "action_type", "intent", "pixel_mean_abs", "pixel_frac_gt10",
                    "uia_changed_any", *BASELINES])
        for r in allrecs:
            w.writerow([r["app"], r["run_id"], r["step"], r["gold_label"], r.get("gold_source"), r["action"].get("type") if isinstance(r["action"], dict) else r["action"],
                        r.get("intent", ""), r["signals"]["pixel_mean_abs"], r["signals"]["pixel_frac_gt10"], r["signals"]["uia_changed_any"],
                        *[r["baseline_predictions"][b] for b in BASELINES]])
    # Compact human-readable report.
    lines = ["# 无训练基线：四款软件汇总", "", f"总步数 {len(allrecs)}；各软件标签数：" + "，".join(f"{a} {report['per_app'][a]['n']}" for a in report["per_app"]), "",
             "| 软件 | 标签 | " + " | ".join(b.split("_")[0] for b in BASELINES) + " |", "|---|---|" + "---|" * len(BASELINES)]
    for app in report["per_app"]:
        for g in GOLD:
            cells = []
            for b in BASELINES:
                recs = [r for r in allrecs if r["app"] == app and r["gold_label"] == g]
                cells.append(str(sum(bool(r["baseline_predictions"][b]) for r in recs)))
            lines.append(f"| {app} | {g} (n={report['per_app'][app]['gold'].get(g, 0)}) | " + " | ".join(cells) + " |")
    lines += ["", "单元格数字 = 该规则在这些步骤上预测“有影响/变了”的条数。success 越高越好；no_effect 与 unexpected 越低越好。", "",
              "| 规则 | success 召回 | no_effect 误报 | unexpected 误收 | 三类准确率 |", "|---|---|---|---|---|"]
    for b in BASELINES:
        m = report["overall"]["baselines"][b]
        lines.append(f"| {b} | {m['success_recall'][0]}/{m['success_recall'][1]} | {m['no_effect_false_positive'][0]}/{m['no_effect_false_positive'][1]} | {m['unexpected_false_accept'][0]}/{m['unexpected_false_accept'][1]} | {m['three_class_accuracy']:.3f} |")
    lines += ["", "分离度 AUC（仅看分数排序，不含动作预期）："]
    for k, v in report["separation"].items():
        lines.append(f"- {k}: success vs no_effect = {v['auc_success_vs_no_effect']:.3f}；success vs unexpected = {v['auc_success_vs_unexpected']:.3f}")
    lines += ["", "结论：所有 B0–B4 只回答“是否变化”，对错两类都有变化时必然混淆；不能作为自动重试门。下一步需动作条件化的后置条件验证或学习模型，并按软件留出测试。"]
    (ROOT / "BASELINE-ALL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
