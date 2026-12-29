"""Build a deterministic, stratified manual-review pack from audited runs.

The blind sheet contains no gold labels. The master sheet keeps gold for later scoring.
This script only prepares samples; it does not claim that a human has reviewed them.
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "review"
SHEETS = OUT / "contact_sheets"
RUNS = {
    "calculator": ROOT / "pilot/runs/calc-pilot-20261229-01",
    "paint": ROOT / "data/runs/paint-standard-20261229-05",
    "charmap": ROOT / "data/runs/charmap-standard-20261229-01",
    "winrar": ROOT / "data/runs/winrar-selection-20261229-01",
}
LABELS = ["success", "no_effect", "unexpected"]
PER_STRATUM = 4
SEED = 20261229


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\segoeui.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def thumb(path: Path, h: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    w = max(1, round(im.width * h / im.height))
    return im.resize((w, h), Image.Resampling.LANCZOS)


def make_sheet(item: dict[str, Any], dst: Path) -> None:
    run = Path(item["run_dir"])
    b = thumb(run / item["record"]["before_image"], 340)
    a = thumb(run / item["record"]["after_image"], 340)
    pad = 20
    head = 112
    foot = 30
    w = max(900, b.width + a.width + pad * 3)
    h = head + 340 + foot + pad
    canvas = Image.new("RGB", (w, h), "#f4f6f8")
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, w, head - 1], fill="#16263d")
    title = f"{item['review_id']}   {item['app_label']}   {item['action_short']}"
    d.text((16, 7), title, font=font(21), fill="#ffffff")
    d.text((16, 38), f"操作意图：{item['record'].get('intent', '')}", font=font(18), fill="#ffe08a")
    d.text((16, 73), "人工复核：请只看操作前/后画面与动作文字，独立判断结果；不要依据原 gold_label。", font=font(15), fill="#d8e4f0")
    x0 = (w - (b.width + a.width + pad)) // 2
    canvas.paste(b, (x0, head + 8))
    canvas.paste(a, (x0 + b.width + pad, head + 8))
    d.rectangle([x0 - 1, head + 7, x0 + b.width, head + 8 + 340], outline="#9aa8b8")
    d.rectangle([x0 + b.width + pad - 1, head + 7, x0 + b.width + pad + a.width, head + 8 + 340], outline="#9aa8b8")
    d.text((x0, head + 355), "← 操作前", font=font(16), fill="#223344")
    d.text((x0 + b.width + pad, head + 355), "← 操作后", font=font(16), fill="#223344")
    canvas.save(dst, quality=88, optimize=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    SHEETS.mkdir(exist_ok=True)
    for old in SHEETS.glob("*.jpg"):
        old.unlink()
    rng = random.Random(SEED)
    picks: list[dict[str, Any]] = []
    for app in RUNS:
        recs = [json.loads(l) for l in (RUNS[app] / "steps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        by = defaultdict(list)
        for i, r in enumerate(recs):
            by[r["gold_label"]].append((i, r))
        for lab in LABELS:
            pool = by.get(lab, [])
            take = min(PER_STRATUM, len(pool))
            chosen = sorted(rng.sample(pool, take), key=lambda x: x[0]) if take else []
            for idx, r in chosen:
                picks.append({"app_key": app, "app_label": r.get("app", app), "run_dir": str(RUNS[app]), "run_id": r["run_id"], "step": r["step"], "record": r, "gold_label": lab})
    rows = []
    for i, p in enumerate(picks, start=1):
        rid = f"REV-{i:03d}"
        r = p["record"]
        act = r["action"]
        act_type = act.get("type") if isinstance(act, dict) else str(act)
        # Keep only short action descriptors, not full arbitrary UI text.
        short = act_type or "action"
        # Keep the file name blind too: no gold label in the path a reviewer sees.
        sheet = SHEETS / f"{rid}_{p['app_key']}.jpg"
        p["review_id"] = rid
        p["action_short"] = short
        make_sheet(p, sheet)
        rows.append({"review_id": rid, "app": p["app_key"], "run_id": p["run_id"], "step": p["step"], "gold_label": p["gold_label"], "gold_source": r.get("gold_source", ""),
                     "action_type": act_type, "action_short": short, "intent": r.get("intent", ""), "label_note": r.get("label_note", ""),
                     "before_image": f"{Path(p['run_dir']).relative_to(ROOT).as_posix()}/{r['before_image']}", "after_image": f"{Path(p['run_dir']).relative_to(ROOT).as_posix()}/{r['after_image']}",
                     "sheet_image": f"review/contact_sheets/{sheet.name}", "reviewer_label": "", "reviewer_confidence": "", "reviewer_notes": ""})
    fields_master = list(rows[0].keys())
    with (OUT / "review_master.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields_master); w.writeheader(); w.writerows(rows)
    blind_fields = ["review_id", "app", "action_type", "intent", "sheet_image", "reviewer_label", "reviewer_confidence", "reviewer_notes"]
    with (OUT / "review_blind.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=blind_fields); w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in blind_fields})
    counts = defaultdict(int)
    for p in picks:
        counts[(p["app_key"], p["gold_label"])] += 1
    summary = {"schema": "manual-review-pack-v1", "seed": SEED, "per_stratum_max": PER_STRATUM, "total": len(rows),
               "strata": {f"{a}/{l}": counts.get((a, l), 0) for a in RUNS for l in LABELS},
               "note": "Sampled from records whose gold labels were already independently re-derived by audit scripts. Human review columns are blank; no human review has been claimed."}
    (OUT / "review_pack.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
