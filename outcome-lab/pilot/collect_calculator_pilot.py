"""Record a controlled Calculator pilot: real mouse clicks, cropped screenshots, UIA before/after."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import winapi
from lab.outcome_baseline import baseline_predictions, change_signals
from lab.snapshot import assert_allowed, capture_state, foreground_info

APP = {
    "app": "Windows Calculator (standard mode)",
    "process": "ApplicationFrameHost.exe",
    "allowed_processes": {"applicationframehost.exe"},
    "allowed_title_contains": "计算器",
    "hwnd": 7012664,
    "neutral_point": [850, 317],
}
RUN_ID = "calc-pilot-20261229-01"
RUN_DIR = ROOT / "pilot" / "runs" / RUN_ID


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calc_state(snapshot: dict[str, Any]) -> dict[str, str]:
    names = [str(n.get("name", "")) for n in snapshot.get("nodes", []) if n.get("type") == "TextControl"]
    expr = next((x[len("表达式为"):].strip() for x in names if x.startswith("表达式为")), "<missing>")
    disp = next((x[len("显示为"):].strip() for x in names if x.startswith("显示为")), "<missing>")
    return {"display": disp, "expression": expr}


def ensure_calc() -> None:
    fg = foreground_info()
    if fg.get("hwnd") != APP["hwnd"] or fg.get("process", "").lower() != "applicationframehost.exe" or APP["allowed_title_contains"] not in fg.get("name", ""):
        raise RuntimeError(f"Calculator is not foreground: {fg}")


def center_of_button(snapshot: dict[str, Any], name: str) -> tuple[int, int]:
    hits = [n for n in snapshot["nodes"] if n.get("type") == "ButtonControl" and n.get("name") == name]
    if len(hits) != 1:
        raise RuntimeError(f"expected one button {name!r}, got {[(h.get('name'), h.get('rect')) for h in hits]}")
    l, t, r, b = hits[0]["rect"]
    if r <= l or b <= t:
        raise RuntimeError(f"button {name!r} has invalid rect {hits[0]['rect']}")
    return (int((l + r) // 2), int((t + b) // 2))


# state expectations are written as [display, expression] after the action.
# gold_override is used only for deliberately erroneous outcomes.
PLAN: list[dict[str, Any]] = [
    # Basic entry and six no-effect controls on an already empty calculator.
    {"target": "七", "intent": "在空计算器中输入数字 7", "expected": ["7", ""]},
    {"target": "八", "intent": "继续输入 8，应显示 78", "expected": ["78", ""]},
    {"target": "Backspace", "intent": "退格删除最后一位，应回到 7", "expected": ["7", ""]},
    {"target": "清除", "intent": "清除当前运算，应回到 0", "expected": ["0", ""]},
    {"target": "清除", "intent": "在已清零时再按清除（无变化对照）", "expected": ["0", ""]},
    {"target": "Backspace", "intent": "在为空时退格（无变化对照）", "expected": ["0", ""]},
    {"target": "正负", "intent": "对 0 切换正负号（无变化对照）", "expected": ["0", ""]},
    {"target": "清除条目", "intent": "在为空时清除条目 CE（无变化对照）", "expected": ["0", ""]},
    {"target": "记忆调用", "intent": "存储为空时尝试调用记忆（无变化对照）", "expected": ["0", ""]},
    {"point": [850, 317], "target_name": "标题栏空白处", "intent": "点在标题栏空白处而非按钮（无变化对照）", "expected": ["0", ""]},
    # 7 + 3 = 10
    {"target": "七", "intent": "计算 7+3：输入 7", "expected": ["7", ""]},
    {"target": "加", "intent": "计算 7+3：按加号", "expected": ["7", "7 +"]},
    {"target": "三", "intent": "计算 7+3：输入 3", "expected": ["3", "7 +"]},
    {"target": "等于", "intent": "计算 7+3：按等于，应得 10", "expected": ["10", "7 + 3="]},
    {"target": "清除", "intent": "算完后清除", "expected": ["0", ""]},
    # 10 x 4 = 40
    {"target": "一", "intent": "计算 10×4：输入十位 1", "expected": ["1", ""]},
    {"target": "零", "intent": "输入个位 0", "expected": ["10", ""]},
    {"target": "乘以", "intent": "按乘号", "expected": ["10", "10 ×"]},
    {"target": "四", "intent": "输入 4", "expected": ["4", "10 ×"]},
    {"target": "等于", "intent": "按等于，应得 40", "expected": ["40", "10 × 4="]},
    {"target": "清除", "intent": "算完后清除", "expected": ["0", ""]},
    # 40 / 5 = 8
    {"target": "四", "intent": "计算 40÷5：输入十位 4", "expected": ["4", ""]},
    {"target": "零", "intent": "输入个位 0", "expected": ["40", ""]},
    {"target": "除以", "intent": "按除号", "expected": ["40", "40 ÷"]},
    {"target": "五", "intent": "输入 5", "expected": ["5", "40 ÷"]},
    {"target": "等于", "intent": "按等于，应得 8", "expected": ["8", "40 ÷ 5="]},
    {"target": "清除", "intent": "算完后清除", "expected": ["0", ""]},
    # sqrt(9) = 3
    {"target": "九", "intent": "计算 √9：输入 9", "expected": ["9", ""]},
    {"target": "平方根", "intent": "按平方根，应得 3", "expected": ["3", "√(9)"]},
    {"target": "清除", "intent": "算完后清除", "expected": ["0", ""]},
    # sqrt(-1): error banner is an unexpected outcome for a request for a numeric result
    {"target": "一", "intent": "负平方根试验：输入 1", "expected": ["1", ""]},
    {"target": "正负", "intent": "取负得到 -1", "expected": ["-1", ""]},
    {"target": "平方根", "intent": "期望得到实数结果，但 -1 没有实数平方根",
     "expected": ["<real-number>", "<numeric-expression>"], "gold_override": "unexpected",
     "label_note": "界面出现“无效输入”错误提示，虽然 UIA 大幅变化但未达成目标"},
    {"target": "清除", "intent": "错误后清除", "expected": ["0", ""]},
    # 8 / 0: error banner
    {"target": "八", "intent": "除以零试验：输入 8", "expected": ["8", ""]},
    {"target": "除以", "intent": "按除号", "expected": ["8", "8 ÷"]},
    {"target": "零", "intent": "输入 0", "expected": ["0", "8 ÷"]},
    {"target": "等于", "intent": "期望算出 8÷0，但除数为零会报错",
     "expected": ["<numeric-result>", "8 ÷"], "gold_override": "unexpected",
     "label_note": "显示“除数不能为零”；虽然有反馈但它不是目标结果"},
    {"target": "清除", "intent": "错误后清除", "expected": ["0", ""]},
    # wrong adjacent button: intended 7 but actual executed click is 9
    {"target": "九", "intent": "本想输入 7，但实际点到了相邻的 9（点错目标）",
     "expected": ["7", ""], "gold_override": "unexpected",
     "label_note": "动作执行成功但点错按钮，得到 9 而不是想要的 7"},
    {"target": "清除", "intent": "收尾清除", "expected": ["0", ""]},
]


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    steps_file = RUN_DIR / "steps.jsonl"
    if steps_file.exists():
        steps_file.unlink()
    log_file = RUN_DIR / "run.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"run {RUN_ID} begins {time.strftime('%Y-%m-%d %H:%M:%S')}; {len(PLAN)} planned steps")
    winapi.bring_to_front(APP["hwnd"])
    time.sleep(0.6)
    ensure_calc()

    # Preflight reset of the scratch calculator: click its own Clear button.
    pre = capture_state(RUN_DIR / "_preflight.png", allowed_processes=APP["allowed_processes"],
                        allowed_title_contains=APP["allowed_title_contains"])
    cx, cy = center_of_button(pre, "清除")
    winapi.click(cx, cy, "left")
    time.sleep(0.55)
    winapi.move_to(*APP["neutral_point"])
    time.sleep(0.3)
    preflight = capture_state(RUN_DIR / "_preflight_after_clear.png", allowed_processes=APP["allowed_processes"],
                              allowed_title_contains=APP["allowed_title_contains"])
    pre_state = calc_state(preflight)
    if pre_state != {"display": "0", "expression": ""}:
        raise RuntimeError(f"preflight clear failed: {pre_state}")
    log(f"preflight cleared: {pre_state}")

    records = []
    for i, item in enumerate(PLAN, start=1):
        ensure_calc()
        winapi.move_to(*APP["neutral_point"])
        time.sleep(0.20)
        bpath = RUN_DIR / f"step_{i:02d}_before.png"
        apath = RUN_DIR / f"step_{i:02d}_after.png"
        before = capture_state(bpath, allowed_processes=APP["allowed_processes"],
                               allowed_title_contains=APP["allowed_title_contains"])
        before_state = calc_state(before)
        if "target" in item:
            x, y = center_of_button(before, item["target"])
            target = item["target"]
            action = {"type": "click_button", "target": target, "button": "left", "x": x, "y": y}
        else:
            x, y = item["point"]
            target = item["target_name"]
            action = {"type": "click_point", "target": target, "button": "left", "x": x, "y": y}
        ensure_calc()
        winapi.click(x, y, "left")
        time.sleep(0.50)
        winapi.move_to(*APP["neutral_point"])
        time.sleep(0.28)
        after = capture_state(apath, allowed_processes=APP["allowed_processes"],
                              allowed_title_contains=APP["allowed_title_contains"])
        after_state = calc_state(after)

        expected = {"display": item["expected"][0], "expression": item["expected"][1]}
        if "gold_override" in item:
            gold = item["gold_override"]
            gold_source = "manual_expected_failure"
        elif after_state == before_state:
            gold = "no_effect"
            gold_source = "controlled_expected_state"
        elif after_state == expected:
            gold = "success"
            gold_source = "controlled_expected_state"
        else:
            gold = "unexpected"
            gold_source = "controlled_expected_state"

        sig = change_signals(bpath, apath, before, after)
        pred = baseline_predictions(sig)
        record = {
            "run_id": RUN_ID, "step": i, "timestamp": time.time(),
            "app": APP["app"], "process": before["foreground"]["process"], "pid": before["foreground"]["pid"],
            "intent": item["intent"], "action": action,
            "expected_state": expected,
            "before_state": before_state, "after_state": after_state,
            "gold_label": gold, "gold_source": gold_source,
            "label_note": item.get("label_note"),
            "before_image": bpath.name, "after_image": apath.name,
            "before_image_sha256": sha256_file(bpath), "after_image_sha256": sha256_file(apath),
            "capture_meta": {
                "window": before["foreground"]["name"], "rect": before["foreground"]["rect"],
                "image_size": before["image_size"], "crop": before["crop"],
                "before_nodes": before["node_count"], "after_nodes": after["node_count"],
                "snapshot_windows_before": [w["name"] for w in before.get("windows", [])],
                "snapshot_windows_after": [w["name"] for w in after.get("windows", [])],
            },
            "signals": sig,
            "baseline_predictions": pred,
        }
        # Keep full UIA snapshots for audit, but only after capture sanitised windows.
        (RUN_DIR / f"step_{i:02d}_before.uia.json").write_text(json.dumps(before, ensure_ascii=False, indent=1), encoding="utf-8")
        (RUN_DIR / f"step_{i:02d}_after.uia.json").write_text(json.dumps(after, ensure_ascii=False, indent=2), encoding="utf-8")
        with steps_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        records.append(record)
        log(f"{i:02d} {target:<10} {before_state['display']!r:>4},{before_state['expression']!r:<10} -> {after_state['display']!r},{after_state['expression']!r:<10} label={gold:<10} pix_mean={sig['pixel_mean_abs']:.4f} pix_frac10={sig['pixel_frac_gt10']:.5f} uia={sig['uia_changed_any']}")

    summary = {
        "run_id": RUN_ID, "total_steps": len(records),
        "labels": dict(Counter(r["gold_label"] for r in records)),
        "started": records[0]["timestamp"], "ended": records[-1]["timestamp"],
        "app": APP["app"], "plan_steps": len(PLAN),
    }
    (RUN_DIR / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    log(f"run ends {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
