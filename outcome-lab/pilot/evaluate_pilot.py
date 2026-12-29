"""Evaluate fixed, training-free change baselines against the controlled Calculator pilot."""
from __future__ import annotations

import json
import statistics as st
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "pilot" / "runs" / "calc-pilot-20261229-01"
STEPS = RUN_DIR / "steps.jsonl"
LABELS = ("success", "no_effect", "unexpected")
RULE_ORDER = [
    "B0_pixel_any_tiny", "B1_pixel_mean_gt_0.5", "B2_pixel_frac_gt10_gt_0.005",
    "B3_uia_changed", "B4_pixel_frac_or_uia",
]
RULE_DESCRIPTIONS = {
    "B0_pixel_any_tiny": "任一像素有任意差异（exact-same 的补集）就判成功",
    "B1_pixel_mean_gt_0.5": "截图 RGB 平均绝对差 > 0.5 判成功",
    "B2_pixel_frac_gt10_gt_0.005": "最大通道差 > 10 的像素占比 > 0.5% 判成功",
    "B3_uia_changed": "UIA 可见状态签名有任何变化判成功",
    "B4_pixel_frac_or_uia": "B2 或 B3 任一为真判成功",
}


def rank_auc(pos: list[float], neg: list[float]) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    vals = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg], key=lambda x: x[0])
    n = len(vals)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[j + 1][0] == vals[i][0]:
            j += 1
        rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[k] = rank
        i = j + 1
    sum_pos = sum(ranks[k] for k in range(n) if vals[k][1] == 1)
    npos, nneg = len(pos), len(neg)
    if npos == 0 or nneg == 0:
        return float("nan")
    return (sum_pos - npos * (npos + 1) / 2.0) / (npos * nneg)


def main() -> None:
    rows = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 41, len(rows)
    counts = Counter(r["gold_label"] for r in rows)
    assert counts == {"success": 32, "no_effect": 6, "unexpected": 3}, counts

    rules: dict[str, Any] = {}
    for rule in RULE_ORDER:
        # These baselines only predict "changed" or "unchanged". We map changed -> success,
        # unchanged -> no_effect; none is able to predict the "unexpected" class.
        pred = {r["step"]: bool(r["baseline_predictions"][rule]) for r in rows}
        tp = sum(1 for r in rows if r["gold_label"] == "success" and pred[r["step"]])
        fn = sum(1 for r in rows if r["gold_label"] == "success" and not pred[r["step"]])
        fp = sum(1 for r in rows if r["gold_label"] != "success" and pred[r["step"]])
        tn = sum(1 for r in rows if r["gold_label"] != "success" and not pred[r["step"]])
        no_fp = sum(1 for r in rows if r["gold_label"] == "no_effect" and pred[r["step"]])
        un_fp = sum(1 for r in rows if r["gold_label"] == "unexpected" and pred[r["step"]])
        correct_3class = sum(1 for r in rows if
                             (r["gold_label"] == "success" and pred[r["step"]]) or
                             (r["gold_label"] == "no_effect" and not pred[r["step"]]))
        rules[rule] = {
            "description": RULE_DESCRIPTIONS[rule],
            "binary_tp_success": tp, "binary_fn_success": fn, "binary_fp_non_success": fp, "binary_tn_non_success": tn,
            "recall_success": round(tp / counts["success"], 4),
            "precision_called_success": round(tp / (tp + fp), 4) if tp + fp else None,
            "specificity_non_success": round(tn / (counts["no_effect"] + counts["unexpected"]), 4),
            "no_effect_false_alarm": f"{no_fp}/{counts['no_effect']}",
            "unexpected_false_accept": f"{un_fp}/{counts['unexpected']}",
            "accuracy_3class": round(correct_3class / len(rows), 4),
            "wrongly_called_success_ids": [r["step"] for r in rows if r["gold_label"] != "success" and pred[r["step"]]],
            "missed_success_ids": [r["step"] for r in rows if r["gold_label"] == "success" and not pred[r["step"]]],
        }

    summary: dict[str, Any] = {}
    for label in LABELS:
        sigs = [r["signals"] for r in rows if r["gold_label"] == label]
        summary[label] = {}
        for key in ("pixel_mean_abs", "pixel_frac_gt10", "pixel_p99"):
            vals = [s[key] for s in sigs]
            summary[label][key] = {"min": round(min(vals), 5), "median": round(st.median(vals), 5),
                                   "max": round(max(vals), 5)}
        summary[label]["uia_changed"] = f"{sum(bool(s['uia_changed_any']) for s in sigs)}/{len(sigs)}"

    pos = [r for r in rows if r["gold_label"] == "success"]
    neg_no = [r for r in rows if r["gold_label"] == "no_effect"]
    neg_all = [r for r in rows if r["gold_label"] != "success"]
    aucs = {}
    for key in ("pixel_mean_abs", "pixel_frac_gt10", "pixel_p99"):
        aucs[key] = {
            "success_vs_no_effect": round(rank_auc([r["signals"][key] for r in pos], [r["signals"][key] for r in neg_no]), 4),
            "success_vs_all_non_success": round(rank_auc([r["signals"][key] for r in pos], [r["signals"][key] for r in neg_all]), 4),
        }

    result = {
        "run": "calc-pilot-20261229-01", "app": "Windows Calculator (standard mode)",
        "n_steps": len(rows), "label_counts": dict(counts),
        "controlled": True, "note": "Small controlled single-app pilot, not the target 2000-step multi-app benchmark.",
        "rules": rules, "score_summary_by_label": summary, "auc": aucs,
        "no_effect_rows": [
            {"step": r["step"], "target": r["action"]["target"], "mean_abs": r["signals"]["pixel_mean_abs"],
             "frac_gt10": r["signals"]["pixel_frac_gt10"], "changed_pixels": r["signals"]["pixel_changed_pixels"],
             "uia_changed": r["signals"]["uia_changed_any"]} for r in neg_no],
        "unexpected_rows": [
            {"step": r["step"], "target": r["action"]["target"], "before": r["before_state"], "after": r["after_state"],
             "mean_abs": r["signals"]["pixel_mean_abs"], "frac_gt10": r["signals"]["pixel_frac_gt10"],
             "uia_changed": r["signals"]["uia_changed_any"]} for r in rows if r["gold_label"] == "unexpected"],
    }
    (RUN_DIR / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines: list[str] = []
    lines.append("# 不训练基线 · Calculator 对照试点（第一轮）")
    lines.append("")
    lines.append("- 运行：`calc-pilot-20261229-01`（Windows 计算器标准模式，41 步）")
    lines.append("- 样本：41 步真实鼠标动作；每步保存操作前、操作后窗口内截图（418×675）、UIA 树、动作与人工设定的预期。")
    lines.append("- 标签：success 32、no_effect 6、unexpected 3。受控试点；不是多软件 2000 步的最终评测集。")
    lines.append("")
    lines.append("## 固定规则（未训练、未按答案调阈值）")
    lines.append("")
    lines.append("| 规则 | 说明 | 成功召回 | 误报/非成功 | no_effect 误报 | unexpected 被当成成功 | 3类准确率 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for rule in RULE_ORDER:
        rr = rules[rule]
        lines.append(f"| {rule} | {rr['description']} | {rr['binary_tp_success']}/32 | {rr['binary_fp_non_success']}/9 | {rr['no_effect_false_alarm']} | {rr['unexpected_false_accept']} | {rr['accuracy_3class']:.3f} |")
    lines.append("")
    lines.append("注：基线只有“变了/没变”两档；上表的准确率把 `unexpected` 视为非成功。")
    lines.append("")
    lines.append("## 分数分布")
    lines.append("")
    lines.append("| 标签 | 像素均值绝对差 min/中位/max | 差>10 像素占比 min/中位/max | p99 min/中位/max | UIA 变化 |")
    lines.append("|---|---|---|---|---:|")
    for label in LABELS:
        s = summary[label]
        lines.append(f"| {label} | {s['pixel_mean_abs']['min']} / {s['pixel_mean_abs']['median']} / {s['pixel_mean_abs']['max']} | {s['pixel_frac_gt10']['min']} / {s['pixel_frac_gt10']['median']} / {s['pixel_frac_gt10']['max']} | {s['pixel_p99']['min']} / {s['pixel_p99']['median']} / {s['pixel_p99']['max']} | {s['uia_changed']} |")
    lines.append("")
    lines.append("## 关键观察")
    lines.append("")
    lines.append("- UIA 变化规则：32/32 个 success 都变化，6/6 no_effect 都不变；但它也把 3/3 个 unexpected 判成“成功”——它只能证明界面变了，不能证明做对。")
    lines.append("- 原始像素“任何差异”规则：把 4/6 个 no_effect 误报为成功。实际是点击后按钮焦点/悬停的微小明暗变化（均值 0.18–0.36，最大通道差 ≤10），不是计算器结果变了。")
    lines.append("- 像素占比>0.5% 规则：无 no_effect 误报，但只抓到 9/32 个成功；很多成功只是表达式文字多了几个像素。")
    lines.append("- 像素均值>0.5 规则：抓到 27/32 个成功，无 no_effect 误报，但同样把 3/3 unexpected 当成功；而且按事后答案把阈值调到 0.36 才可分开，等于调参，不算无训练对照。")
    lines.append("- 3 个 unexpected：sqrt(-1) 出现“无效输入”、8÷0 出现“除数不能为零”、点错按钮得到 9 而不是目标 7。屏幕和 UIA 都大幅/明确变化，因此“变化检测”全部误收。")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.append("这组基线适合做“界面有没有反应”的对照，不能判断“这一步的目标做成没有”。下一步必须把观察到的状态变化与动作的预期后置条件对齐；在获得未见软件评测以前，不应据此自动重试。")
    lines.append("")
    lines.append("## 未完成（本试点的边界）")
    lines.append("")
    lines.append("- 只有一个软件（计算器）、单一主题、单一会话；n=41，仅用于打通采集→标签→基线→报告流程。")
    lines.append("- 仍需扩展到至少 10 个日常软件、约 2000 步、人工抽查 gold、按软件和日期分组，以及真正未见软件/新布局测试。")
    (RUN_DIR / "BASELINE-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nWROTE {RUN_DIR / 'evaluation.json'}\nWROTE {RUN_DIR / 'BASELINE-REPORT.md'}")


if __name__ == "__main__":
    main()
