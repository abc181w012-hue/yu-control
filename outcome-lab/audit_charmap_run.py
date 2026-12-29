"""Independent audit of the Character Map outcome run from saved PNGs and UIA JSON."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RD = ROOT / "data" / "runs" / "charmap-standard-20261229-01"
MAP = json.loads((ROOT / "charmap_cell_map.json").read_text(encoding="utf-8"))["mapping"]


def state_from_uia(path: Path) -> dict[str, Any]:
    snap = json.loads(path.read_text(encoding="utf-8"))
    nodes = snap["nodes"]
    edit = next(n for n in nodes if n.get("type") == "EditControl" and "复制字符" in (n.get("name") or ""))
    copy = next(n for n in nodes if n.get("type") == "ButtonControl" and n.get("name") == "复制(C)")
    text = (edit.get("value") or "").rstrip("\r")
    return {"text": text, "text_len": len(text), "copy_enabled": bool(copy.get("enabled"))}


def pixel_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    assert a.shape == b.shape
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    per_pixel = diff.max(axis=2)
    return {
        "mean_abs": float(diff.mean()),
        "frac_gt10": float((per_pixel > 10).mean()),
        "frac_gt30": float((per_pixel > 30).mean()),
        "max": int(diff.max()),
        "changed_pixels": int((per_pixel > 0).sum()),
        "total_pixels": int(per_pixel.size),
    }


def predicted_label(action: dict[str, Any], before: dict[str, Any], after: dict[str, Any],
                    expected_state: dict[str, Any]) -> tuple[str, str]:
    if action["type"] == "click_button":
        return ("no_effect", "unchanged") if after == before else ("unexpected", "changed unexpectedly")
    intended = expected_state["appended_char"]
    expected_text = before["text"] + intended
    if after["text"] == expected_text and after["copy_enabled"]:
        return "success", "intended append and copy enabled"
    if len(after["text"]) == len(before["text"]) + 1 and after["text"].startswith(before["text"]):
        return "unexpected", f"appended {after['text'][len(before['text']):]!r}, intended {intended!r}"
    return "unexpected", f"text after {after['text']!r}, expected {expected_text!r}"


def main() -> None:
    recs = [json.loads(line) for line in (RD / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads((RD / "run_summary.json").read_text(encoding="utf-8"))
    mismatches: list[dict[str, Any]] = []
    gold_counts: Counter[str] = Counter()
    signal_max_error = {"mean_abs": 0.0, "frac_gt10": 0.0, "frac_gt30": 0.0, "changed_pixels": 0.0}
    clean_all = True
    append_checks = 0
    wrong_append_checks = 0
    b0_success: Counter[bool] = Counter()
    b1_success: Counter[bool] = Counter()
    b2_success: Counter[bool] = Counter()
    b3_success: Counter[bool] = Counter()
    b4_success: Counter[bool] = Counter()
    baseline_true_by_gold: dict[str, Counter[str]] = {}
    baseline_keys = ["B0_pixel_any_tiny", "B1_pixel_mean_gt_0.5", "B2_pixel_frac_gt10_gt_0.005", "B3_uia_changed", "B4_pixel_frac_or_uia"]
    by_label: dict[str, dict[str, list[float]]] = {}

    for i, rec in enumerate(recs, start=1):
        if rec["step"] != i:
            mismatches.append({"step": i, "issue": "step counter gap", "got": rec["step"]})
        before_img = np.asarray(Image.open(RD / rec["before_image"]).convert("RGB"))
        after_img = np.asarray(Image.open(RD / rec["after_image"]).convert("RGB"))
        if before_img.shape != (528, 556, 3) or after_img.shape != (528, 556, 3):
            clean_all = False
            mismatches.append({"step": i, "issue": "image shape", "shape": [list(before_img.shape), list(after_img.shape)]})
        meta = rec["capture_meta"]
        if meta.get("snapshot_windows_before") != ["字符映射表"] or meta.get("snapshot_windows_after") != ["字符映射表"]:
            clean_all = False
            mismatches.append({"step": i, "issue": "windows not clean", "meta": meta})
        if meta.get("rect") != [18, 80, 590, 616] or meta.get("crop") != [26, 80, 582, 608]:
            clean_all = False
            mismatches.append({"step": i, "issue": "unexpected window rect/crop", "meta": meta})

        ps = pixel_stats(before_img, after_img)
        rec_sig = rec["signals"]
        signal_max_error["mean_abs"] = max(signal_max_error["mean_abs"], abs(ps["mean_abs"] - rec_sig["pixel_mean_abs"]))
        signal_max_error["frac_gt10"] = max(signal_max_error["frac_gt10"], abs(ps["frac_gt10"] - rec_sig["pixel_frac_gt10"]))
        signal_max_error["frac_gt30"] = max(signal_max_error["frac_gt30"], abs(ps["frac_gt30"] - rec_sig["pixel_frac_gt30"]))
        signal_max_error["changed_pixels"] = max(signal_max_error["changed_pixels"], abs(ps["changed_pixels"] - rec_sig["pixel_changed_pixels"]))

        bs = state_from_uia(RD / f"step_{i:03d}_before.uia.json")
        as_ = state_from_uia(RD / f"step_{i:03d}_after.uia.json")
        if bs != rec["before_state"] or as_ != rec["after_state"]:
            mismatches.append({"step": i, "issue": "uia state mismatch", "uia": [bs, as_], "record": [rec["before_state"], rec["after_state"]]})
        gold, why = predicted_label(rec["action"], bs, as_, rec["expected_state"])
        gold_counts[gold] += 1
        gold_baseline = baseline_true_by_gold.setdefault(gold, Counter())
        for key in baseline_keys:
            if rec["baseline_predictions"][key]:
                gold_baseline[key] += 1
        if gold != rec["gold_label"]:
            mismatches.append({"step": i, "issue": "label mismatch", "independent": gold, "recorded": rec["gold_label"]})

        if rec["action"]["type"] == "select_and_append_char":
            row, col = rec["action"]["grid_cell"]["row"], rec["action"]["grid_cell"]["col"]
            mapped = MAP[f"{row},{col}"]
            appended = as_["text"][len(bs["text"]):]
            if rec["action"]["selected_char_by_map"] != mapped or appended != mapped:
                mismatches.append({"step": i, "issue": "appended char does not match grid map", "map": mapped, "action": rec["action"], "appended": appended})
            append_checks += 1
            if gold == "unexpected":
                wrong_append_checks += 1
            else:
                b0_success[rec["baseline_predictions"]["B0_pixel_any_tiny"]] += 1
                b1_success[rec["baseline_predictions"]["B1_pixel_mean_gt_0.5"]] += 1
                b2_success[rec["baseline_predictions"]["B2_pixel_frac_gt10_gt_0.005"]] += 1
                b3_success[rec["baseline_predictions"]["B3_uia_changed"]] += 1
                b4_success[rec["baseline_predictions"]["B4_pixel_frac_or_uia"]] += 1

        bucket = by_label.setdefault(gold, {"mean_abs": [], "frac_gt10": [], "uia_changed": []})
        bucket["mean_abs"].append(ps["mean_abs"])
        bucket["frac_gt10"].append(ps["frac_gt10"])
        bucket["uia_changed"].append(bool(rec["signals"]["uia_changed_any"]))

    if summary["labels"] != dict(gold_counts):
        mismatches.append({"issue": "run_summary labels differ", "summary": summary["labels"], "independent": dict(gold_counts)})

    dist: dict[str, Any] = {}
    for lab, b in by_label.items():
        m = np.array(b["mean_abs"]); f = np.array(b["frac_gt10"])
        dist[lab] = {"n": int(len(m)), "pixel_mean_abs": {"min": float(m.min()), "median": float(np.median(m)), "max": float(m.max())},
                     "frac_gt10": {"min": float(f.min()), "median": float(np.median(f)), "max": float(f.max())},
                     "uia_changed_true": int(sum(b["uia_changed"]))}

    baseline_summary = {
        label: {"n": gold_counts[label], **{key: {"true": gold_baseline[key], "false": gold_counts[label] - gold_baseline[key]} for key in baseline_keys}}
        for label, gold_baseline in baseline_true_by_gold.items()
    }
    out = {
        "schema": "outcome-audit-v1", "run_id": summary["run_id"], "audited_at": "2026-12-29",
        "n_steps": len(recs), "gold_labels": dict(gold_counts), "recorded_labels": summary["labels"],
        "mismatches": mismatches, "clean_crop_all_steps": clean_all,
        "signal_max_abs_error_vs_recomputed": signal_max_error,
        "appends_checked_against_grid_map": append_checks, "wrong_appends_checked": wrong_append_checks,
        "distributions_by_gold": dist,
        "baseline_on_appends_only": {
            "note": "Counts are [predicted_false_count, predicted_true_count] among 62 success appends. Intentional wrong-append unexpected results are in baseline_by_gold.",
            "B0_pixel_any_tiny": [b0_success[False], b0_success[True]],
            "B1_pixel_mean_gt_0.5": [b1_success[False], b1_success[True]],
            "B2_pixel_frac_gt10_gt_0.005": [b2_success[False], b2_success[True]],
            "B3_uia_changed": [b3_success[False], b3_success[True]],
            "B4_pixel_frac_or_uia": [b4_success[False], b4_success[True]],
        },
        "baseline_by_gold": baseline_summary,
    }
    (ROOT / "audit_charmap_run01.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
