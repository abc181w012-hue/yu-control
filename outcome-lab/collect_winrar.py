"""Collect controlled file-selection outcomes in WinRAR on a private sandbox folder."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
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
from lab.snapshot import capture_state, process_name, uia_state

SANDBOX = ROOT / "winrar-sandbox"
WINRAR = Path(r"C:\Program Files\WinRAR\WinRAR.exe")
RUN_ID = "winrar-selection-20261229-01"
APP = "WinRAR 7.x GUI file list, dedicated synthetic sandbox folder"
TITLE_TOKEN = "winrar-sandbox"
ALLOWED = {"WinRAR.exe"}
NEUTRAL = (100, 1100)
SIZES = {"file1.txt": 10, "file2.txt": 20, "file3.txt": 30, "file4.txt": 40}


def prepare_sandbox() -> None:
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    (SANDBOX / "alpha").mkdir(parents=True)
    (SANDBOX / "beta").mkdir()
    for i, (name, size) in enumerate(SIZES.items(), start=1):
        (SANDBOX / name).write_bytes(bytes([64 + i]) * size)
    (SANDBOX / "alpha" / "a1.txt").write_bytes(b"alpha-one\n")
    (SANDBOX / "beta" / "b1.txt").write_bytes(b"beta-one\n")


def find_window() -> dict[str, Any]:
    s = uia_state(max_depth=2, max_nodes=80)
    for w in s["windows"]:
        if TITLE_TOKEN in (w.get("name") or "") and process_name(int(w["pid"])).lower() == "winrar.exe":
            return w
    raise RuntimeError("no WinRAR sandbox window found")


def state(snap: dict[str, Any]) -> dict[str, Any]:
    nodes = snap["nodes"]
    path = next(str(n.get("value") or "") for n in nodes
                if n.get("type") == "EditControl" and "winrar-sandbox" in str(n.get("value") or ""))
    status = None
    for n in nodes:
        name = n.get("name") or ""
        if name.startswith("已经选择"):
            status = name
            break
    if status:
        m = re.search(r"已经选择\s*(\d+)\s*字节\((\d+)\s*个文件\)", status)
        if not m:
            raise RuntimeError(f"unparsed WinRAR selection status: {status!r}")
        sel_bytes, sel_count = int(m.group(1)), int(m.group(2))
    else:
        sel_bytes, sel_count = 0, 0
    items = [str(n.get("name")) for n in nodes if n.get("type") == "ListItemControl" and n.get("name")]
    total = next((str(n.get("name")) for n in nodes if str(n.get("name") or "").startswith("总计")), None)
    return {"path": path, "selection_bytes": sel_bytes, "selection_count": sel_count,
            "selection_status": status, "items": items, "total_text": total}


def item_center(snap: dict[str, Any], name: str) -> tuple[int, int]:
    node = next(n for n in snap["nodes"] if n.get("type") == "ListItemControl" and n.get("name") == name and n.get("rect"))
    l, t, r, b = node["rect"]
    return int(l + (r - l) * 0.25), int((t + b) // 2)


def main() -> None:
    prepare_sandbox()
    proc = subprocess.Popen([str(WINRAR), str(SANDBOX)])
    try:
        winfo = None
        for _ in range(40):
            time.sleep(0.25)
            try:
                winfo = find_window()
                break
            except RuntimeError:
                pass
        if winfo is None:
            raise RuntimeError("WinRAR window did not appear")
        hwnd = int(winfo["hwnd"])
        winapi.bring_to_front(hwnd)
        time.sleep(0.6)
        rec = RunRecorder(RUN_ID, APP, ALLOWED, TITLE_TOKEN, max_depth=10, max_nodes=800, crop_inset=(0, 0, 0, 0))
        rd = rec.run_dir
        print(f"run {RUN_ID} dir={rd} hwnd={hwnd}", flush=True)
        t0 = time.time()
        pre_path = rd / "_preflight.png"
        pre = capture_state(pre_path, allowed_processes=ALLOWED, allowed_title_contains=TITLE_TOKEN,
                            max_depth=10, max_nodes=800, crop_inset=(0, 0, 0, 0))
        st0 = state(pre)
        expected_items = ["..", "alpha", "beta", "file1.txt", "file2.txt", "file3.txt", "file4.txt"]
        if st0["path"] != str(SANDBOX) or st0["selection_bytes"] != 0 or st0["selection_count"] != 0 or st0["items"] != expected_items:
            raise RuntimeError(f"WinRAR preflight mismatch: {st0}")
        for name, size in SIZES.items():
            if (SANDBOX / name).stat().st_size != size:
                raise RuntimeError(f"sandbox size mismatch {name}")
        print(f"preflight ok items={len(st0['items'])} total={st0['total_text']}", flush=True)

        # Each plan item names an intended selection result. A matching expected change is
        # success; a matching unchanged state is no_effect; any mismatch is unexpected.
        plan: list[dict[str, Any]] = [
            {"action": "click_item", "item": "file1.txt", "expected": (10, 1), "intent": "单击 file1.txt，选中 10 字节的它"},
            {"action": "click_item", "item": "file2.txt", "expected": (20, 1), "intent": "单击 file2.txt，改为只选中它"},
            {"action": "click_item", "item": "file3.txt", "expected": (30, 1), "intent": "单击 file3.txt，改为只选中它"},
            {"action": "click_item", "item": "file4.txt", "expected": (40, 1), "intent": "单击 file4.txt，改为只选中它"},
            {"action": "click_item", "item": "file4.txt", "expected": (40, 1), "intent": "再次单击已选中的 file4.txt，预期保持选中不变"},
            {"action": "click_item", "item": "file1.txt", "expected": (10, 1), "intent": "单击 file1.txt，改为只选中 10 字节的它"},
            {"action": "click_item", "item": "file1.txt", "expected": (10, 1), "intent": "再次单击已选中的 file1.txt，预期保持不变"},
            {"action": "click_item", "item": "file3.txt", "expected": (30, 1), "intent": "单击 file3.txt，改为只选中它"},
            {"action": "click_item", "item": "file3.txt", "expected": (30, 1), "intent": "再次单击已选中的 file3.txt，预期保持不变"},
            {"action": "click_blank", "expected": (0, 0), "intent": "单击列表空白处取消选择"},
            {"action": "click_blank", "expected": (0, 0), "intent": "再次单击空白处，预期仍无选择"},
            {"action": "click_item", "item": "file2.txt", "expected": (20, 1), "intent": "单击 file2.txt"},
            {"action": "click_item", "item": "file4.txt", "expected": (40, 1), "intent": "单击 file4.txt"},
            {"action": "click_item", "item": "file2.txt", "expected": (20, 1), "intent": "单击 file2.txt"},
            {"action": "click_item", "item": "file2.txt", "expected": (20, 1), "intent": "再次单击已选中的 file2.txt，预期保持不变"},
            {"action": "click_blank", "expected": (0, 0), "intent": "单击空白处取消选择"},
            {"action": "click_item", "item": "file1.txt", "expected": (10, 1), "intent": "单击 file1.txt 作为多选起点"},
            {"action": "ctrl_click_item", "item": "file2.txt", "expected": (30, 2), "intent": "按住 Ctrl 单击 file2.txt，追加到选择"},
            {"action": "ctrl_click_item", "item": "file3.txt", "expected": (60, 3), "intent": "按住 Ctrl 单击 file3.txt，追加到选择"},
            {"action": "ctrl_click_item", "item": "file4.txt", "expected": (100, 4), "intent": "按住 Ctrl 单击 file4.txt，追加到选择"},
            {"action": "ctrl_click_item", "item": "file2.txt", "expected": (80, 3), "intent": "按住 Ctrl 单击已选的 file2.txt，把它取消选择"},
            {"action": "ctrl_click_item", "item": "file4.txt", "expected": (40, 2), "intent": "按住 Ctrl 单击已选的 file4.txt，把它取消选择"},
            {"action": "ctrl_click_item", "item": "file1.txt", "expected": (30, 1), "intent": "按住 Ctrl 单击已选的 file1.txt，把它取消选择"},
            {"action": "ctrl_click_item", "item": "file3.txt", "expected": (0, 0), "intent": "按住 Ctrl 单击最后一个已选的 file3.txt，取消全部选择"},
            {"action": "click_blank", "expected": (0, 0), "intent": "已无选择时再单击空白处，预期保持不变"},
            {"action": "click_item", "item": "file2.txt", "expected": (20, 1), "intent": "单击 file2.txt 选中它"},
            {"action": "ctrl_click_item", "item": "file3.txt", "expected": (30, 1), "intent": "本想只选 file3.txt，但误按着 Ctrl 点了它（预期只胜 30 字节）"},
            {"action": "click_item", "item": "file1.txt", "expected": (10, 1), "intent": "恢复普通单击 file1.txt，清除多选并只选它"},
            {"action": "ctrl_click_item", "item": "file3.txt", "expected": (30, 1), "intent": "本想只选 file3.txt，却忘了松开 Ctrl 直接点它"},
            {"action": "click_item", "item": "file3.txt", "expected": (30, 1), "intent": "普通单击 file3.txt，清除多选并只选它"},
            {"action": "click_item", "item": "file4.txt", "expected": (40, 1), "intent": "普通单击 file4.txt，改为只选它"},
            {"action": "ctrl_click_item", "item": "file2.txt", "expected": (20, 1), "intent": "本想只选 file2.txt，但 Ctrl 没松开导致多选"},
            {"action": "click_item", "item": "file2.txt", "expected": (20, 1), "intent": "普通单击 file2.txt 清除多选"},
            {"action": "ctrl_click_item", "item": "file4.txt", "expected": (40, 1), "intent": "本想只选 file4.txt，但误按着 Ctrl"},
            {"action": "click_item", "item": "file1.txt", "expected": (10, 1), "intent": "普通单击 file1.txt 清除多选"},
            {"action": "ctrl_click_item", "item": "file1.txt", "expected": (10, 1), "intent": "只选 file1.txt 时再次 Ctrl 单击它，本想保持选中（实际将取消）"},
            {"action": "click_item", "item": "file2.txt", "expected": (20, 1), "intent": "普通单击 file2.txt"},
            {"action": "ctrl_click_item", "item": "file2.txt", "expected": (20, 1), "intent": "只选 file2.txt 时再次 Ctrl 单击它，本想保持选中（实际将取消）"},
            {"action": "click_item", "item": "file3.txt", "expected": (30, 1), "intent": "普通单击 file3.txt"},
            {"action": "ctrl_click_item", "item": "file4.txt", "expected": (70, 2), "intent": "Ctrl 单击 file4.txt，追加选择"},
            {"action": "ctrl_click_item", "item": "file4.txt", "expected": (30, 1), "intent": "再次 Ctrl 单击已选的 file4.txt，取消它"},
            {"action": "ctrl_click_item", "item": "file1.txt", "expected": (40, 2), "intent": "Ctrl 单击 file1.txt，追加选择"},
            {"action": "ctrl_click_item", "item": "file2.txt", "expected": (60, 3), "intent": "Ctrl 单击 file2.txt，追加选择"},
            {"action": "click_blank", "expected": (0, 0), "intent": "单击列表空白处取消全部选择"},
            {"action": "click_item", "item": "file4.txt", "expected": (40, 1), "intent": "单击 file4.txt"},
            {"action": "click_item", "item": "file4.txt", "expected": (40, 1), "intent": "再次单击已选中的 file4.txt，预期保持不变"},
            {"action": "click_item", "item": "file2.txt", "expected": (20, 1), "intent": "单击 file2.txt"},
            {"action": "ctrl_click_item", "item": "file1.txt", "expected": (30, 2), "intent": "Ctrl 单击 file1.txt，追加选择"},
            {"action": "click_blank", "expected": (0, 0), "intent": "单击列表空白处取消全部选择"},
            {"action": "click_blank", "expected": (0, 0), "intent": "已无选择时再单击空白处，预期保持不变"},
        ]

        counts: Counter[str] = Counter()
        for idx, item in enumerate(plan, start=1):
            winapi.move_to(*NEUTRAL)
            time.sleep(0.22)
            step = rec.begin_step()
            if step != idx:
                raise RuntimeError("step counter drifted")
            bp, bs = rec.capture(step, "before")
            bstate = state(bs)
            exp_bytes, exp_count = item["expected"]
            exp_state = {"path": str(SANDBOX), "selection_bytes": exp_bytes, "selection_count": exp_count}
            kind = item["action"]
            if kind == "click_blank":
                l, t, r, b = bs["nodes"][0]["rect"]
                point = (int(l + 900), int(t + 680))
                action = {"type": "click_blank", "button": "left", "x": point[0], "y": point[1], "modifiers": []}
                winapi.click(*point)
                time.sleep(0.42)
            else:
                name = item["item"]
                point = item_center(bs, name)
                if kind == "ctrl_click_item":
                    action = {"type": "ctrl_click_item", "button": "left", "x": point[0], "y": point[1],
                              "modifiers": ["ctrl"], "selected_target": name}
                    winapi.key_down("CTRL")
                    try:
                        time.sleep(0.10)
                        winapi.click(*point)
                        time.sleep(0.12)
                    finally:
                        winapi.key_up("CTRL")
                    time.sleep(0.32)
                else:
                    action = {"type": "click_item", "button": "left", "x": point[0], "y": point[1],
                              "modifiers": [], "selected_target": name}
                    winapi.click(*point)
                    time.sleep(0.42)
            winapi.move_to(*NEUTRAL)
            time.sleep(0.28)
            ap, as_ = rec.capture(step, "after")
            astate = state(as_)
            matched = astate["path"] == str(SANDBOX) and astate["selection_bytes"] == exp_bytes and astate["selection_count"] == exp_count
            before_pair = (bstate["selection_bytes"], bstate["selection_count"])
            after_pair = (astate["selection_bytes"], astate["selection_count"])
            if matched:
                if after_pair == before_pair and astate["path"] == bstate["path"]:
                    gold, note = "no_effect", None
                else:
                    gold, note = "success", None
            else:
                gold = "unexpected"
                note = f"期望选择 {exp_bytes} 字节/{exp_count} 个，实际为 {astate['selection_bytes']} 字节/{astate['selection_count']} 个；status={astate['selection_status']!r}"
            rec.record(step, intent=item["intent"], action=action, expected_state=exp_state,
                       before_state=bstate, after_state=astate, gold_label=gold,
                       gold_source="controlled_uia_winrar_status_oracle", label_note=note,
                       before_path=bp, after_path=ap, before_snap=bs, after_snap=as_)
            counts[gold] += 1
            print(f"{step:03d} {kind:<16} {item.get('item','blank'):<10} exp=({exp_bytes},{exp_count}) actual=({astate['selection_bytes']},{astate['selection_count']}) {gold:<10}", flush=True)

        summary = rec.finalize({
            "split": "dev_controlled", "group": "winrar", "date": "2026-12-29",
            "plan": "50 WinRAR selection steps on 4 synthetic files of sizes 10/20/30/40 bytes: plain-click single select, repeat-click and blank controls, Ctrl add/remove, 6 deliberate modifier mistakes.",
            "labels_expected": dict(counts),
            "notes": "Screenshots are pure window crops of the dedicated D:\\YuControl\\outcome-lab\\winrar-sandbox window only; UIA status line '已经选择 N 字节(K 个文件)' supplies the semantic selection oracle. No archive/user files touched.",
        })
        print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
        print(f"elapsed={time.time()-t0:.1f}s", flush=True)
    finally:
        try:
            proc.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    main()
