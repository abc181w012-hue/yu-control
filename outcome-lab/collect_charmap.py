"""Collect controlled append-character outcomes from a fresh Windows Character Map window."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import winapi
from lab.recorder import RunRecorder
from lab.snapshot import capture_state, foreground_info, process_name, uia_state

RUN_ID = "charmap-standard-20261229-01"
APP = "Windows Character Map (charmap.exe, Arial, default single-char mode)"
ALLOWED = {"charmap.exe"}
TITLE = "字符映射表"
NEUTRAL = (100, 1100)
CROP_INSET = (8, 0, 8, 8)
CELL_MAP = json.loads((ROOT / "charmap_cell_map.json").read_text(encoding="utf-8"))["mapping"]


def charmap_hwnd() -> int:
    for w in uia_state(max_depth=2, max_nodes=40)["windows"]:
        if process_name(int(w["pid"])).lower() == "charmap.exe" and w["name"] == TITLE:
            return int(w["hwnd"])
    raise RuntimeError("no Character Map window found; launch charmap.exe first")


def state(snap: dict[str, Any]) -> dict[str, Any]:
    nodes = snap["nodes"]
    edit = next(n for n in nodes if n.get("type") == "EditControl" and "复制字符" in (n.get("name") or ""))
    copy = next(n for n in nodes if n.get("type") == "ButtonControl" and n.get("name") == "复制(C)")
    text = (edit.get("value") or "").rstrip("\r")
    return {"text": text, "text_len": len(text), "copy_enabled": bool(copy.get("enabled"))}


def center_of(snap: dict[str, Any], name: str) -> tuple[int, int]:
    node = next(n for n in snap["nodes"] if n.get("name") == name and n.get("rect"))
    l, t, r, b = node["rect"]
    return int((l + r) // 2), int((t + b) // 2)


def cell_center(snap: dict[str, Any], row: int, col: int) -> tuple[int, int]:
    grid = next(n for n in snap["nodes"] if n.get("name") == "字符网格" and n.get("rect"))
    l, t, r, b = grid["rect"]
    x = l + (col + 0.5) * (r - l) / 20.0
    y = t + (row + 0.5) * (b - t) / 10.0
    return round(x), round(y)


def main() -> None:
    hwnd = charmap_hwnd()
    winapi.bring_to_front(hwnd)
    time.sleep(0.5)
    rec = RunRecorder(RUN_ID, APP, ALLOWED, TITLE, max_depth=8, max_nodes=1200,
                      crop_inset=CROP_INSET)
    rd = rec.run_dir
    print(f"run {RUN_ID} dir={rd}", flush=True)
    t0 = time.time()

    pre_path = rd / "_preflight.png"
    pre = capture_state(pre_path, allowed_processes=ALLOWED, allowed_title_contains=TITLE,
                        max_depth=8, max_nodes=1200, crop_inset=CROP_INSET)
    st0 = state(pre)
    if st0["text"] != "" or st0["copy_enabled"] or pre["image_size"] != [556, 528]:
        raise RuntimeError(f"Character Map preflight requires a fresh empty window, got {st0} {pre['image_size']}")
    print(f"preflight ok {st0}", flush=True)

    plan: list[dict[str, Any]] = [{"kind": "disabled_copy", "intent": "字符为空且复制按钮禁用时点击复制（预期无可见变化对照）"}]
    plan.append({"kind": "default_select", "intent": "尚未点选任何字符时直接点选择（预期不追加字符）"})

    success_cells: list[tuple[int, int]] = []
    success_cells += [(0, c) for c in range(15, 20)]
    success_cells += [(1, c) for c in range(0, 5)]
    success_cells += [(1, c) for c in range(12, 20)]
    success_cells += [(2, c) for c in range(0, 18)]
    success_cells += [(3, c) for c in range(4, 20)]
    success_cells += [(4, c) for c in range(0, 10)]
    for row, col in success_cells:
        ch = CELL_MAP[f"{row},{col}"]
        plan.append({"kind": "append", "row": row, "col": col, "expected_char": ch,
                     "intent": f"选中字符 {ch!r} 并点选择，期望在复制字符框末尾追加 {ch!r}"})

    wrong_pairs = [
        ("!", (1, 10)), ("A", (0, 19)), ("z", (4, 7)), ("7", (2, 11)), ("m", (4, 1)),
        ("Q", (0, 16)), ("b", (3, 6)), ("&", (0, 4)), ("Z", (0, 18)), ("$", (0, 2)),
    ]
    for expected, (row, col) in wrong_pairs:
        plan.append({"kind": "append", "row": row, "col": col, "expected_char": expected, "wrong": True,
                     "intent": f"本想追加 {expected!r}，但点到了相邻格子（实际为 {CELL_MAP[f'{row},{col}']!r}）"})

    counts: Counter[str] = Counter()
    for idx, item in enumerate(plan, start=1):
        winapi.move_to(*NEUTRAL)
        time.sleep(0.20)
        step = rec.begin_step()
        if step != idx:
            raise RuntimeError("step counter drifted")
        bp, bs = rec.capture(step, "before")
        bstate = state(bs)
        kind = item["kind"]
        if kind in ("disabled_copy", "default_select"):
            button = "复制(C)" if kind == "disabled_copy" else "选择(S)"
            x, y = center_of(bs, button)
            action = {"type": "click_button", "target": button, "button": "left", "x": x, "y": y}
            winapi.click(x, y, "left")
            time.sleep(0.45)
            winapi.move_to(*NEUTRAL)
            time.sleep(0.30)
            ap, as_ = rec.capture(step, "after")
            astate = state(as_)
            if astate == bstate:
                gold, source, note = "no_effect", "controlled_uia_oracle", None
                expected_state = {"state_after": "unchanged"}
            else:
                gold, source = "unexpected", "controlled_uia_oracle"
                note = f"预期不追加字符，实际复制字符框由 {bstate['text']!r} 变为 {astate['text']!r}"
                expected_state = {"state_after": "unchanged"}
            rec.record(step, intent=item["intent"], action=action, expected_state=expected_state,
                       before_state=bstate, after_state=astate, gold_label=gold, gold_source=source,
                       label_note=note, before_path=bp, after_path=ap, before_snap=bs, after_snap=as_)
            counts[gold] += 1
            print(f"{step:03d} {kind:<14} {gold:<10} text={astate['text']!r} copy={astate['copy_enabled']}", flush=True)
            continue

        row, col, expected = item["row"], item["col"], item["expected_char"]
        gx, gy = cell_center(bs, row, col)
        sx, sy = center_of(bs, "选择(S)")
        action = {"type": "select_and_append_char", "button": "left",
                  "grid_cell": {"row": row, "col": col}, "click_points": [[gx, gy], [sx, sy]],
                  "intended_char": expected, "selected_char_by_map": CELL_MAP[f"{row},{col}"]}
        winapi.click(gx, gy, "left")
        time.sleep(0.16)
        winapi.click(sx, sy, "left")
        time.sleep(0.42)
        winapi.move_to(*NEUTRAL)
        time.sleep(0.28)
        ap, as_ = rec.capture(step, "after")
        astate = state(as_)
        expected_text = bstate["text"] + expected
        appended = astate["text"][len(bstate["text"]):] if len(astate["text"]) >= len(bstate["text"]) else "<lost>"
        expected_state = {"text": expected_text, "appended_char": expected}
        if astate["text"] == expected_text and astate["copy_enabled"]:
            gold, source, note = "success", "controlled_uia_text_oracle", None
        elif len(astate["text"]) == len(bstate["text"]) + 1 and astate["text"].startswith(bstate["text"]):
            gold, source = "unexpected", "controlled_uia_text_oracle"
            note = f"期望追加 {expected!r}，实际复制字符框追加了 {appended!r}"
        else:
            gold, source = "unexpected", "controlled_uia_text_oracle"
            note = f"期望在 {bstate['text']!r} 后追加 {expected!r}，实际为 {astate['text']!r}"
        rec.record(step, intent=item["intent"], action=action, expected_state=expected_state,
                   before_state=bstate, after_state=astate, gold_label=gold, gold_source=source,
                   label_note=note, before_path=bp, after_path=ap, before_snap=bs, after_snap=as_)
        counts[gold] += 1
        print(f"{step:03d} APPEND row={row} col={col} expected={expected!r} actual={CELL_MAP[f'{row},{col}']!r} appended={appended!r} {gold:<10} text_len={astate['text_len']}", flush=True)

    summary = rec.finalize({
        "split": "dev_controlled", "group": "charmap", "date": "2026-12-29",
        "plan": "disabled-copy/no-selection controls, all 62 alphanumeric single-character appends, 10 deliberate wrong-cell appends",
        "labels_expected": dict(counts),
        "notes": "Fresh Character Map, Arial, single-char selection. Screenshot is window crop with 8px DWM shadow padding removed on left/right and 8px bottom. Gold uses edit-control text after real clicks.",
    })
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
