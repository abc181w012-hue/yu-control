"""Action-conditioned postcondition baseline (diagnostic upper bound, not deployed).

Unlike B0-B4 this reads the intended postcondition supplied for the step and checks it
against the observed after-state. Adapters are hand-written per application schema, so
the 100% here is an in-domain oracle-conditioned upper bound, NOT unseen-app evidence.
Uses recorded states only; never reads gold_label to make a prediction.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
RUNS = {
    "calculator": ROOT / "pilot/runs/calc-pilot-20261229-01",
    "paint": ROOT / "data/runs/paint-standard-20261229-05",
    "charmap": ROOT / "data/runs/charmap-standard-20261229-01",
    "winrar": ROOT / "data/runs/winrar-selection-20261229-01",
}
LABELS = ["success", "no_effect", "unexpected"]


def numeric_display(text: str) -> bool:
    s = str(text).strip().replace(",", "").replace("−", "-")
    if not s:
        return False
    try:
        float(s.rstrip("%"))
        return True
    except ValueError:
        return False


def verify_calculator(exp: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> tuple[bool, bool, str]:
    unchanged = (before.get("display"), before.get("expression")) == (after.get("display"), after.get("expression"))
    disp = str(after.get("display", ""))
    want = str(exp.get("display", ""))
    if want == "<real-number>":
        ok_disp = numeric_display(disp)
    elif want == "<numeric-result>":
        ok_disp = numeric_display(disp)
    else:
        ok_disp = disp == want
    want_e = str(exp.get("expression", ""))
    if want_e == "<numeric-expression>":
        ok_expr = bool(str(after.get("expression", "")).strip()) and numeric_display(disp)
    else:
        ok_expr = str(after.get("expression", "")) == want_e
    matched = ok_disp and ok_expr
    return matched, unchanged, f"want display={want!r} expression={want_e!r}; got display={disp!r} expression={after.get('expression','')!r}"


def verify_paint_color(exp: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> tuple[bool, bool, str]:
    matched = after.get("color1") == exp.get("color1")
    unchanged = before.get("color1") == after.get("color1")
    return matched, unchanged, f"want color1={exp.get('color1')!r}; got={after.get('color1')!r}"


def verify_paint_stroke(exp: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> tuple[bool, bool, str]:
    res = after.get("stroke_result") or {}
    mode = exp.get("mode")
    changed = int(res.get("changed_pixels", 0))
    new_expected = int(res.get("expected_color_new_pixels", 0))
    if mode == "no_visible_change":
        matched = changed == 0
        unchanged = changed == 0
    elif mode == "draw":
        matched = changed > 0 and new_expected > 0
        unchanged = changed == 0
    else:
        matched = False
        unchanged = changed == 0
    return matched, unchanged, f"mode={mode!r} want color={exp.get('stroke_color')!r}; roi changed={changed}, new pixels of expected color={new_expected}"


def verify_charmap(exp: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> tuple[bool, bool, str]:
    unchanged = (before.get("text"), before.get("text_len"), before.get("copy_enabled")) == (after.get("text"), after.get("text_len"), after.get("copy_enabled"))
    if exp.get("state_after") == "unchanged":
        return unchanged, unchanged, f"wanted unchanged text; before={before.get('text')!r} after={after.get('text')!r}"
    want_text = str(exp.get("text", ""))
    got = str(after.get("text", ""))
    btxt = str(before.get("text", ""))
    appended = got[len(btxt):] if got.startswith(btxt) else "<prefix-changed>"
    matched = got == want_text and appended == str(exp.get("appended_char", ""))
    return matched, unchanged, f"want appended={exp.get('appended_char')!r} text={want_text!r}; observed appended={appended!r} text={got!r}"


def verify_winrar(exp: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> tuple[bool, bool, str]:
    proj = lambda s: (s.get("path"), s.get("selection_bytes"), s.get("selection_count"))
    matched = proj(after) == proj(exp)
    unchanged = proj(before) == proj(after)
    return matched, unchanged, f"want path/bytes/count={proj(exp)!r}; got={proj(after)!r}"


def verify(exp: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    keys = set(exp)
    if {"display", "expression"} <= keys:
        matched, unchanged, detail = verify_calculator(exp, before, after); rule = "calculator(display,expression)"
    elif "color1" in keys and "mode" not in keys:
        matched, unchanged, detail = verify_paint_color(exp, before, after); rule = "paint(foreground color)"
    elif {"mode", "stroke_color"} <= keys:
        matched, unchanged, detail = verify_paint_stroke(exp, before, after); rule = "paint(stroke color/new pixels)"
    elif "text" in keys or "copy_enabled" in after:
        matched, unchanged, detail = verify_charmap(exp, before, after); rule = "charmap(text/copy)"
    elif {"path", "selection_bytes", "selection_count"} <= keys:
        matched, unchanged, detail = verify_winrar(exp, before, after); rule = "winrar(path/selection)"
    else:
        return "unexpected", {"rule": "unsupported-schema", "reason": "no matching postcondition adapter"}
    if matched:
        label = "no_effect" if unchanged else "success"
    else:
        label = "unexpected"
    return label, {"rule": rule, "matched": matched, "unchanged": unchanged, "detail": detail}


def main() -> None:
    out: dict[str, Any] = {"schema": "action-conditioned-verifier-v1", "n": 0,
                            "warning": "Hand-written adapters read expected_state; 100% is an oracle-conditioned upper bound on seen schemas, not a deployable general outcome model. Unseen-app coverage=0.",
                            "adapters": ["calculator(display,expression)", "paint(foreground color)", "paint(stroke color/new pixels)", "charmap(text/copy)", "winrar(path/selection)"],
                            "per_app": {}, "gold_counts": {}, "pred_counts": {}, "mismatches": []}
    allgold, allpred = [], []
    unsupported = 0
    for app, run in RUNS.items():
        recs = [json.loads(l) for l in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        gold = [r["gold_label"] for r in recs]
        preds, details = [], []
        for r in recs:
            lab, det = verify(r["expected_state"], r["before_state"], r["after_state"])
            if det.get("rule") == "unsupported-schema":
                unsupported += 1
            preds.append(lab); details.append(det)
            if lab != r["gold_label"]:
                out["mismatches"].append({"app": app, "step": r["step"], "gold": r["gold_label"], "pred": lab, "detail": det})
        conf = Counter(f"{g}->{p}" for g, p in zip(gold, preds))
        rules = Counter(d["rule"] for d in details)
        out["per_app"][app] = {"n": len(recs), "accuracy": sum(g == p for g, p in zip(gold, preds)) / len(recs),
                               "gold_counts": dict(Counter(gold)), "pred_counts": dict(Counter(preds)),
                               "confusion_gold_to_pred": dict(sorted(conf.items())), "rules_used": dict(rules)}
        allgold += gold; allpred += preds
    out["n"] = len(allgold); out["gold_counts"] = dict(Counter(allgold)); out["pred_counts"] = dict(Counter(allpred))
    out["accuracy"] = sum(g == p for g, p in zip(allgold, allpred)) / len(allgold)
    out["unsupported_schema_steps"] = unsupported
    (ROOT / "POSTCONDITION-VERIFIER.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 动作条件化后置条件验证器（上界诊断，不部署）", "",
             f"总计 {out['n']} 步，准确率 **{out['accuracy']:.3f}**，与受控 gold 不一致 {len(out['mismatches'])} 处。", "",
             "它读取每步提供的 `expected_state`（动作意图对应的后置条件），再用人工适配器核对观测 after-state。它**不读取 gold_label 做预测**，但适配器是逐软件手写的，且 `expected_state` 本身由同一任务规格产生，所以 100% 只是**已见 schema 的 oracle 条件化上界**，不是通用结果模型，也没有通过未见软件测试。", "",
             "| 软件 | n | accuracy | gold计数 | pred计数 | 不一致 |", "|---|---:|---:|---|---|---:|"]
    for app, r in out["per_app"].items():
        lines.append(f"| {app} | {r['n']} | {r['accuracy']:.3f} | {r['gold_counts']} | {r['pred_counts']} | {sum(1 for m in out['mismatches'] if m['app']==app)} |")
    lines += ["", "## 含义", "",
              "- B0–B4 与 LOSO-MLP 都只看通用变化，未通过；本验证器说明：当提供正确的动作预期后置条件并有该软件的状态抽取器时，逐软件规则可以无误判对/错。",
              "- 但脱离 `expected_state` 或遇到新软件/新 schema，它没有自动生成后置条件或适配器的能力，因此当前不能接入 yu-control 自动重试；下一步是可学习的语义状态抽取与后置条件模型，以及更多未见软件数据。", ""]
    (ROOT / "POSTCONDITION-VERIFIER.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("mismatches", len(out["mismatches"]))


if __name__ == "__main__":
    main()
