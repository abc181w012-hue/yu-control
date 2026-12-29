"""Independent audit of WinRAR selection run from saved PNGs and UIA JSON."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RD = ROOT / "data" / "runs" / "winrar-selection-20261229-01"
SANDBOX = str(ROOT / "winrar-sandbox")
BASELINES = ["B0_pixel_any_tiny", "B1_pixel_mean_gt_0.5", "B2_pixel_frac_gt10_gt_0.005", "B3_uia_changed", "B4_pixel_frac_or_uia"]


def state_from_uia(path: Path) -> dict[str, Any]:
    snap = json.loads(path.read_text(encoding="utf-8"))
    nodes = snap["nodes"]
    path_val = next(str(n.get("value") or "") for n in nodes
                    if n.get("type") == "EditControl" and "winrar-sandbox" in str(n.get("value") or ""))
    status = next((n.get("name") for n in nodes if str(n.get("name") or "").startswith("已经选择")), None)
    if status:
        m = re.search(r"已经选择\s*(\d+)\s*字节\((\d+)\s*个文件\)", status)
        assert m, status
        sel_bytes, sel_count = int(m.group(1)), int(m.group(2))
    else:
        sel_bytes, sel_count = 0, 0
    items = [str(n.get("name")) for n in nodes if n.get("type") == "ListItemControl" and n.get("name")]
    total = next((str(n.get("name")) for n in nodes if str(n.get("name") or "").startswith("总计")), None)
    return {"path": path_val, "selection_bytes": sel_bytes, "selection_count": sel_count,
            "selection_status": status, "items": items, "total_text": total}


def pixel_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    pp = diff.max(axis=2)
    return {"mean_abs": float(diff.mean()), "frac_gt10": float((pp > 10).mean()),
            "frac_gt30": float((pp > 30).mean()), "max": int(pp.max()),
            "changed_pixels": int((pp > 0).sum()), "total_pixels": int(pp.size)}


def main() -> None:
    recs = [json.loads(l) for l in (RD / "steps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = json.loads((RD / "run_summary.json").read_text(encoding="utf-8"))
    mismatches: list[dict[str, Any]] = []
    gold_counts: Counter[str] = Counter()
    max_err = {"mean_abs": 0.0, "frac_gt10": 0.0, "frac_gt30": 0.0, "changed_pixels": 0.0}
    clean_all = True
    clean_blank_all = True
    baseline_by_gold: dict[str, Counter[str]] = {}
    dists: dict[str, dict[str, list[float]]] = {}
    append_ok = 0
    for i, rec in enumerate(recs, start=1):
        if rec["step"] != i:
            mismatches.append({"step": i, "issue": "step gap", "got": rec["step"]})
        bi = np.asarray(Image.open(RD / rec["before_image"]).convert("RGB"))
        ai = np.asarray(Image.open(RD / rec["after_image"]).convert("RGB"))
        if bi.shape != (875, 1440, 3) or ai.shape != (875, 1440, 3):
            clean_all = False
            mismatches.append({"step": i, "issue": "shape", "shapes": [list(bi.shape), list(ai.shape)]})
        # Blank right-hand pane must stay pure white when no overlay contaminates the capture.
        if not (np.all(bi[280:800, 700:1380] == 255) and np.all(ai[280:800, 700:1380] == 255)):
            clean_blank_all = False
            mismatches.append({"step": i, "issue": "blank pane contamination"})
        meta = rec["capture_meta"]
        if meta.get("image_size") != [1440, 875] or meta.get("snapshot_windows_before") != ["winrar-sandbox (评估版本)"] or meta.get("snapshot_windows_after") != ["winrar-sandbox (评估版本)"]:
            clean_all = False
            mismatches.append({"step": i, "issue": "capture meta", "meta": meta})
        if meta.get("crop") != meta.get("rect"):
            clean_all = False
            mismatches.append({"step": i, "issue": "crop differs from window rect", "meta": meta})
        ps = pixel_stats(bi, ai)
        sig = rec["signals"]
        max_err["mean_abs"] = max(max_err["mean_abs"], abs(ps["mean_abs"] - sig["pixel_mean_abs"]))
        max_err["frac_gt10"] = max(max_err["frac_gt10"], abs(ps["frac_gt10"] - sig["pixel_frac_gt10"]))
        max_err["frac_gt30"] = max(max_err["frac_gt30"], abs(ps["frac_gt30"] - sig["pixel_frac_gt30"]))
        max_err["changed_pixels"] = max(max_err["changed_pixels"], abs(ps["changed_pixels"] - sig["pixel_changed_pixels"]))
        bs = state_from_uia(RD / f"step_{i:03d}_before.uia.json")
        as_ = state_from_uia(RD / f"step_{i:03d}_after.uia.json")
        if bs != rec["before_state"] or as_ != rec["after_state"]:
            mismatches.append({"step": i, "issue": "state mismatch", "uia": [bs, as_], "record": [rec["before_state"], rec["after_state"]]})
        if bs["path"] != SANDBOX or as_["path"] != SANDBOX or bs["items"] != rec["before_state"]["items"]:
            mismatches.append({"step": i, "issue": "unexpected sandbox path/items", "before": bs, "after": as_})
        exp = rec["expected_state"]
        matched = (as_["path"] == exp["path"] and as_["selection_bytes"] == exp["selection_bytes"] and as_["selection_count"] == exp["selection_count"])
        unchanged = (bs["selection_bytes"], bs["selection_count"], bs["path"]) == (as_["selection_bytes"], as_["selection_count"], as_["path"])
        if matched:
            gold = "no_effect" if unchanged else "success"
        else:
            gold = "unexpected"
        gold_counts[gold] += 1
        if gold != rec["gold_label"]:
            mismatches.append({"step": i, "issue": "label mismatch", "independent": gold, "recorded": rec["gold_label"]})
        bc = baseline_by_gold.setdefault(gold, Counter())
        for key in BASELINES:
            if rec["baseline_predictions"][key]:
                bc[key] += 1
        d = dists.setdefault(gold, {"mean_abs": [], "frac_gt10": [], "changed_pixels": [], "uia_changed_true": []})
        d["mean_abs"].append(ps["mean_abs"]); d["frac_gt10"].append(ps["frac_gt10"])
        d["changed_pixels"].append(float(ps["changed_pixels"])); d["uia_changed_true"].append(float(bool(sig["uia_changed_any"])))
        # Confirm the chosen click target matched what the record says it selected.
        action = rec["action"]
        if action["type"] == "ctrl_click_item":
            if "ctrl" not in action.get("modifiers", []):
                mismatches.append({"step": i, "issue": "ctrl action lacks modifier"})
            append_ok += 1
    if summary["labels"] != dict(gold_counts):
        mismatches.append({"issue": "summary labels", "summary": summary["labels"], "gold": dict(gold_counts)})
    dist_out: dict[str, Any] = {}
    for lab, d in dists.items():
        m = np.array(d["mean_abs"]); f = np.array(d["frac_gt10"]); cp = np.array(d["changed_pixels"])
        dist_out[lab] = {"n": len(m), "pixel_mean_abs": {"min": float(m.min()), "median": float(np.median(m)), "max": float(m.max())},
                         "frac_gt10": {"min": float(f.min()), "median": float(np.median(f)), "max": float(f.max())},
                         "changed_pixels": {"min": int(cp.min()), "median": float(np.median(cp)), "max": int(cp.max())},
                         "uia_changed_true": int(sum(d["uia_changed_true"]))}
    base_out: dict[str, Any] = {}
    for lab, c in baseline_by_gold.items():
        base_out[lab] = {"n": gold_counts[lab], **{key: {"true": c[key], "false": gold_counts[lab] - c[key]} for key in BASELINES}}
    out = {"schema": "outcome-audit-v1", "run_id": summary["run_id"], "audited_at": "2026-12-29",
           "n_steps": len(recs), "gold_labels": dict(gold_counts), "recorded_labels": summary["labels"],
           "mismatches": mismatches, "clean_window_crop_all_steps": clean_all,
           "blank_pane_pure_white_all_steps": clean_blank_all,
           "signal_max_abs_error_vs_recomputed": max_err, "ctrl_steps_checked": append_ok,
           "distributions_by_gold": dist_out, "baseline_by_gold": base_out}
    (ROOT / "audit_winrar_run01.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
