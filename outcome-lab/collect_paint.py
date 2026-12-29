"""Collect controlled brush/colour outcomes from a fresh blank Windows Paint window."""
from __future__ import annotations

import ctypes
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import winapi
from lab.recorder import RunRecorder
from lab.snapshot import capture_state, foreground_info, process_name, uia_state

RUN_ID = "paint-standard-20261229-05"
APP = "Windows Paint (mspaint, fresh blank canvas, default brush)"
ALLOWED = {"mspaint.exe"}
TITLE = "画图"
NEUTRAL = (100, 1100)

PALETTE_RGB = {
    "黑色": (0, 0, 0), "灰色": (127, 127, 127), "深红色": (136, 0, 21),
    "红色": (237, 28, 36), "橙色": (255, 127, 39), "黄色": (255, 242, 0),
    "绿色": (34, 177, 76), "青绿": (0, 162, 232), "靛蓝色": (63, 72, 204),
    "紫色": (163, 73, 164), "白色": (255, 255, 255), "褐色": (185, 122, 87),
    "玫瑰红": (255, 174, 201), "金色": (255, 201, 14),
}
STROKE_COLORS = ["红色", "橙色", "绿色", "青绿", "靛蓝色", "紫色", "深红色", "褐色", "玫瑰红", "金色"]
WRONG_PAIRS = [
    ("紫色", "青绿"), ("红色", "紫色"), ("靛蓝色", "橙色"),
    ("橙色", "绿色"), ("绿色", "红色"), ("青绿", "靛蓝色"),
]
MIN_NEW_COLOR_PIXELS = 40


def hide_known_overlays() -> None:
    """Hide only the known desktop-pet Electron window so it cannot occlude screenshots."""
    user32 = ctypes.windll.user32
    cb_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        title = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, title, n + 1)
        if "dsh-pet" in title.value and "桌宠" in title.value:
            pid = ctypes.c_ulong()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if process_name(pid.value).lower() == "electron.exe":
                user32.ShowWindow(hwnd, 0)
                print(f"hid overlay hwnd={hwnd} title={title.value!r}", flush=True)
        return True

    user32.EnumWindows(cb_type(callback), 0)


def find_paint_hwnd() -> int:
    fg = foreground_info()
    if fg["process"].lower() == "mspaint.exe" and TITLE in fg["name"]:
        return int(fg["hwnd"])
    for w in uia_state(max_depth=1, max_nodes=1)["windows"]:
        if process_name(int(w["pid"])).lower() == "mspaint.exe" and TITLE in (w["name"] or ""):
            return int(w["hwnd"])
    raise RuntimeError("no Paint window found")


def paint_state(snap: dict[str, Any]) -> dict[str, Any]:
    names = [(n.get("type"), n.get("name", "")) for n in snap.get("nodes", [])]
    c1 = next((name[len("颜色 1: "):] for typ, name in names if typ == "RadioButtonControl" and name.startswith("颜色 1: ")), "<missing>")
    c2 = next((name[len("颜色 2: "):] for typ, name in names if typ == "RadioButtonControl" and name.startswith("颜色 2: ")), "<missing>")
    undo = next((bool(n.get("enabled")) for n in snap["nodes"] if n.get("type") == "ButtonControl" and n.get("name") in ("撤消", "撤销")), None)
    redo = next((bool(n.get("enabled")) for n in snap["nodes"] if n.get("type") == "ButtonControl" and n.get("name") in ("重做",)), None)
    return {"color1": c1, "color2": c2, "undo_enabled": undo, "redo_enabled": redo}


def palette_center(snap: dict[str, Any], name: str) -> tuple[int, int]:
    hits = [n for n in snap["nodes"] if n.get("type") == "ListItemControl" and n.get("name") == name and n.get("rect")]
    hits = [h for h in hits if h["rect"][2] > h["rect"][0] and h["rect"][3] > h["rect"][1]]
    if len(hits) != 1:
        raise RuntimeError(f"palette entry {name!r}: expected one visible hit, got {[h['rect'] for h in hits]}")
    l, t, r, b = hits[0]["rect"]
    return (int((l + r) // 2), int((t + b) // 2))


def roi_for_points(points: list[tuple[int, int]], crop: list[int], pad: int = 12) -> list[int]:
    ox, oy = crop[0], crop[1]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs) - ox - pad, min(ys) - oy - pad, max(xs) - ox + pad + 1, max(ys) - oy + pad + 1]


def roi_metrics(before_path: Path, after_path: Path, roi: list[int], expected_rgb: tuple[int, int, int], actual_rgb: tuple[int, int, int]) -> dict[str, Any]:
    a = np.asarray(Image.open(before_path).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(after_path).convert("RGB"), dtype=np.int16)
    x0, y0, x1, y1 = roi
    ra, rb = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    diff = np.max(np.abs(rb - ra), axis=2)
    changed = diff > 0

    def near(img: np.ndarray, rgb: tuple[int, int, int], tol: int = 12) -> np.ndarray:
        return np.max(np.abs(img - np.asarray(rgb, dtype=np.int16)), axis=2) <= tol

    exp_before, exp_after = int(near(ra, expected_rgb).sum()), int(near(rb, expected_rgb).sum())
    act_before, act_after = int(near(ra, actual_rgb).sum()), int(near(rb, actual_rgb).sum())
    dom = None
    if changed.any():
        vals, counts = np.unique(rb[changed].reshape(-1, 3), axis=0, return_counts=True)
        dom = [int(v) for v in vals[int(counts.argmax())]]
    return {
        "roi": [int(v) for v in roi], "changed_pixels": int(changed.sum()),
        "expected_color_before_pixels": exp_before, "expected_color_after_pixels": exp_after,
        "expected_color_new_pixels": exp_after - exp_before,
        "actual_color_before_pixels": act_before, "actual_color_after_pixels": act_after,
        "actual_color_new_pixels": act_after - act_before,
        "dominant_changed_rgb": dom,
    }


def assert_clean_screen(path: Path) -> None:
    """Abort if an OS toast or another overlay intrudes on the reserved right canvas strip."""
    img = np.asarray(Image.open(path).convert("RGB"))
    # Reserved area is to the right of every planned stroke and inside the white canvas.
    strip = img[270:895, 1220:1335]
    dirty = int(np.any(strip < 245, axis=2).sum())
    if dirty:
        raise RuntimeError(f"screen contamination in reserved right canvas strip: {dirty} non-white pixels; invalidate run")


def main() -> None:
    hide_known_overlays()
    hwnd = find_paint_hwnd()
    winapi.bring_to_front(hwnd)
    time.sleep(0.5)
    rec = RunRecorder(RUN_ID, APP, ALLOWED, TITLE, max_depth=14, max_nodes=1500)
    rd = rec.run_dir
    print(f"run {RUN_ID} dir={rd}", flush=True)
    t0 = time.time()

    def settle(after_action: float = 0.48) -> None:
        time.sleep(after_action)
        winapi.move_to(*NEUTRAL)
        time.sleep(0.32)

    # Preflight: must be a fresh blank Paint, with default black foreground and no existing strokes.
    pre_path = rd / "_preflight.png"
    pre = capture_state(pre_path, allowed_processes=ALLOWED, allowed_title_contains=TITLE, max_depth=14, max_nodes=1500)
    assert_clean_screen(pre_path)
    st0 = paint_state(pre)
    if st0["color1"] != "黑色" or st0["color2"] != "白色":
        raise RuntimeError(f"Paint preflight expects fresh black/white, got {st0}")
    arr = np.asarray(Image.open(pre_path).convert("RGB"))
    # Canvas region measured from this window capture; only assert it is white, never save outside-window pixels.
    canvas = pre["crop"]
    ox, oy = canvas[0], canvas[1]
    canvas_crop = arr[(382 - oy):(1000 - oy), (400 - ox):(1520 - ox)]
    nonwhite = int(np.any(canvas_crop < 250, axis=2).sum())
    if nonwhite > 0:
        raise RuntimeError(f"Paint canvas is not blank (non-white pixels in probe region: {nonwhite}); restart Paint first")
    print(f"preflight ok {st0} size={pre['image_size']} nonwhite={nonwhite}", flush=True)

    # Build action plan. Each item is executed with a real mouse click or drag.
    plan: list[dict[str, Any]] = []
    for target, intent in [("红色", "选择红色为前景色"), ("红色", "再次点击已经选中的红色（无变化对照）")]:
        plan.append({"kind": "color", "target": target, "expected": target, "intent": intent})
    for target, intent in [("紫色", "改选紫色"), ("绿色", "本想改选黄色，但实际点到绿色（选错色）"), ("黄色", "改正为黄色"), ("绿色", "改回绿色"), ("绿色", "再点已选中的绿色（无变化对照）"), ("橙色", "改选橙色"), ("橙色", "再点已选中的橙色（无变化对照）"), ("青绿", "改选青绿"), ("青绿", "再点已选中的青绿（无变化对照）"), ("白色", "改选白色"), ("白色", "再点已选中的白色（无变化对照）"), ("黑色", "改回黑色")]:
        if "本想" in intent:
            plan.append({"kind": "color", "target": target, "expected": "黄色", "intent": intent})
        else:
            plan.append({"kind": "color", "target": target, "expected": target, "intent": intent})
    plan.append({"kind": "color", "target": "褐色", "expected": "靛蓝色", "intent": "本想改选靛蓝色，但实际点到褐色（选错色）"})
    plan.append({"kind": "color", "target": "灰色", "expected": "深红色", "intent": "本想改选深红色，但实际点到灰色（选错色）"})

    rows = [410 + 28 * r for r in range(20)]
    slots = [(row, x0, x1, side) for row in rows for side, (x0, x1) in [("L", (480, 760)), ("R", (900, 1380))]]

    # 28 successful strokes, preceded by selecting the colour for each stroke.
    for i, (y, x0, x1, side) in enumerate(slots[:28]):
        color = STROKE_COLORS[i % len(STROKE_COLORS)]
        plan.append({"kind": "color", "target": color, "expected": color, "intent": f"为下一笔选择{color}前景色"})
        pts_abs = [(x0 + j * (x1 - x0) // 24, y + (3 if ((i + j) % 4 == 0) else 0)) for j in range(25)]
        plan.append({"kind": "stroke", "expected": color, "points": pts_abs, "mode": "draw", "slot": f"row{i//2}-{side}", "intent": f"用{color}画笔在空白画布第{i//2 + 1}行{('左' if side == 'L' else '右')}区画一条线"})

    # Six wrong-colour strokes: wrong palette click followed by painting with that wrong colour.
    for j, (expected_color, actual_color) in enumerate(WRONG_PAIRS):
        y, x0, x1, side = slots[28 + j]
        plan.append({"kind": "color", "target": actual_color, "expected": expected_color, "intent": f"本想选{expected_color}，实际点到{actual_color}（选错色）"})
        pts_abs = [(x0 + k * (x1 - x0) // 24, y) for k in range(25)]
        plan.append({"kind": "stroke", "expected": expected_color, "points": pts_abs, "mode": "draw", "slot": f"row{14 + j//2}-{side}", "intent": f"打算用{expected_color}画线，但当前画笔仍是{actual_color}，结果画出了错误颜色"})

    # White on blank white is a real brush action with no visible state change.
    plan.append({"kind": "color", "target": "白色", "expected": "白色", "intent": "选择白色画笔，准备做无可见变化对照"})
    for j, (y, x0, x1, side) in enumerate(slots[34:40]):
        pts_abs = [(x0 + k * (x1 - x0) // 24, y) for k in range(25)]
        plan.append({"kind": "stroke", "expected": "白色", "points": pts_abs, "mode": "no_visible_change", "slot": f"row{17 + j//2}-{side}", "intent": f"用白色画笔在同样是白色的空白区域{('左' if side == 'L' else '右')}侧画线（预期无可见变化对照）"})

    counts = Counter()
    for idx, item in enumerate(plan, start=1):
        winapi.move_to(*NEUTRAL)
        time.sleep(0.16)
        step = rec.begin_step()
        if step != idx:
            raise RuntimeError("step counter drifted")
        bp, bs = rec.capture(step, "before")
        bstate = paint_state(bs)
        if item["kind"] == "color":
            tx, ty = palette_center(bs, item["target"])
            action = {"type": "click_palette_color", "target": item["target"], "button": "left", "x": tx, "y": ty,
                      "expected_color": item["expected"]}
            winapi.click(tx, ty, "left")
            settle(0.38)
            ap, as_ = rec.capture(step, "after")
            assert_clean_screen(ap)
            astate = paint_state(as_)
            if astate["color1"] == item["expected"] and bstate["color1"] != item["expected"]:
                gold, source, note = "success", "controlled_ui_state", None
            elif astate == bstate:
                gold, source, note = "no_effect", "controlled_ui_state", None
            else:
                gold, source = "unexpected", "controlled_expected_color"
                note = f"期望前景色变为{item['expected']}，实际为{astate['color1']}"
            rec.record(step, intent=item["intent"], action=action, expected_state={"color1": item["expected"]},
                       before_state=bstate, after_state=astate, gold_label=gold, gold_source=source,
                       label_note=note, before_path=bp, after_path=ap, before_snap=bs, after_snap=as_)
            counts[gold] += 1
            print(f"{step:03d} COLOR {item['target']:<4} {bstate['color1']} -> {astate['color1']} {gold:<10} pmean={rec.records[-1]['signals']['pixel_mean_abs']:.5f} uia={rec.records[-1]['signals']['uia_changed_any']}", flush=True)
        else:
            exp_color = item["expected"]
            actual_color = bstate["color1"]
            exp_rgb, act_rgb = PALETTE_RGB[exp_color], PALETTE_RGB[actual_color]
            roi = roi_for_points(item["points"], bs["crop"])
            # Paint consumes the first synthetic drag after a palette click as a
            # non-committing preview (verified on fresh processes); repeating the
            # identical path once commits real ink, and the preview dot vanishes.
            needs_prime = idx == 1 or plan[idx - 2]["kind"] == "color"
            action = {"type": "brush_drag", "button": "left", "points": [[int(x), int(y)] for x, y in item["points"]],
                      "expected_color": exp_color, "brush_color_at_before": actual_color, "slot": item["slot"],
                      "physical_drags": 2 if needs_prime else 1}
            winapi.drag(item["points"], "left")
            if needs_prime:
                time.sleep(0.42)
                winapi.drag(item["points"], "left")
            settle(0.55)
            ap, as_ = rec.capture(step, "after")
            assert_clean_screen(ap)
            astate = paint_state(as_)
            metrics = roi_metrics(bp, ap, roi, exp_rgb, act_rgb)
            astate["stroke_result"] = metrics
            expected_state = {"stroke_color": exp_color, "roi_abs": roi, "mode": item["mode"]}
            if item["mode"] == "no_visible_change":
                gold = "no_effect" if metrics["changed_pixels"] == 0 else "unexpected"
                source = "controlled_pixel_oracle"
                note = None if gold == "no_effect" else "白笔画在空白处本应无可见变化，但 ROI 出现了差异"
            elif metrics["changed_pixels"] == 0:
                gold, source, note = "unexpected", "controlled_pixel_oracle", "预期出现新笔画，但 ROI 没有任何变化"
            elif actual_color == exp_color and metrics["expected_color_new_pixels"] >= MIN_NEW_COLOR_PIXELS:
                gold, source, note = "success", "controlled_pixel_oracle", None
            elif actual_color != exp_color and metrics["actual_color_new_pixels"] >= MIN_NEW_COLOR_PIXELS and metrics["expected_color_new_pixels"] < MIN_NEW_COLOR_PIXELS:
                gold, source = "unexpected", "controlled_pixel_oracle"
                note = f"期望{exp_color}笔画，但当前画笔是{actual_color}，画面出现了错误颜色"
            else:
                gold, source, note = "unexpected", "controlled_pixel_oracle", "ROI 变化不符合预期的颜色与位置"
            rec.record(step, intent=item["intent"], action=action, expected_state=expected_state,
                       before_state=bstate, after_state=astate, gold_label=gold, gold_source=source,
                       label_note=note, before_path=bp, after_path=ap, before_snap=bs, after_snap=as_)
            counts[gold] += 1
            sig = rec.records[-1]["signals"]
            print(f"{step:03d} STROKE expected={exp_color:<4} actual={actual_color:<4} {gold:<10} roi_chg={metrics['changed_pixels']:>5} exp_new={metrics['expected_color_new_pixels']:>5} act_new={metrics['actual_color_new_pixels']:>5} dom={metrics['dominant_changed_rgb']} pmean={sig['pixel_mean_abs']:.5f} uia={sig['uia_changed_any']}", flush=True)

    summary = rec.finalize({
        "split": "dev_controlled", "group": "paint", "date": "2026-12-29",
        "plan": "colour selection + brush strokes + no-effect white-on-white + wrong-colour failures",
        "labels_expected": dict(counts), "overlay_hidden": True,
        "notes": "Fresh Windows Paint window, default brush, 1152x720 canvas visible through 1536x960 crop. Pixel oracle checks colour-tinted stroke pixels in expected ROI.",
    })
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
