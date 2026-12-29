"""Shared step recorder for controlled real-app outcome collection."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .outcome_baseline import baseline_predictions, change_signals
from .snapshot import capture_state


ROOT = Path(__file__).resolve().parent.parent
CSV_COLUMNS = [
    "step", "intent", "action_type", "target", "expected_state", "before_state",
    "after_state", "gold_label", "gold_source", "label_note", "pixel_mean_abs",
    "pixel_frac_gt10", "pixel_p99", "pixel_max", "uia_changed_any", "B0", "B1",
    "B2", "B3", "B4",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)


class RunRecorder:
    """Owns one run directory and enforces the same sanitized capture path for every app."""

    def __init__(self, run_id: str, app: str, allowed_processes: set[str],
                 allowed_title_contains: str, *, run_dir: Path | None = None,
                 max_depth: int = 14, max_nodes: int = 1800,
                 crop_inset: tuple[int, int, int, int] = (0, 0, 0, 0)) -> None:
        self.run_id = run_id
        self.app = app
        self.allowed_processes = allowed_processes
        self.allowed_title_contains = allowed_title_contains
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.crop_inset = crop_inset
        self.run_dir = run_dir or (ROOT / "data" / "runs" / run_id)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.steps_path = self.run_dir / "steps.jsonl"
        if self.steps_path.exists():
            raise FileExistsError(f"refusing to append to existing run: {self.steps_path}")
        self.records: list[dict[str, Any]] = []
        self._step = 0

    def begin_step(self) -> int:
        self._step += 1
        return self._step

    def capture(self, step: int, phase: str) -> tuple[Path, dict[str, Any]]:
        if phase not in ("before", "after"):
            raise ValueError(phase)
        path = self.run_dir / f"step_{step:03d}_{phase}.png"
        snap = capture_state(path, allowed_processes=self.allowed_processes,
                             allowed_title_contains=self.allowed_title_contains,
                             max_depth=self.max_depth, max_nodes=self.max_nodes,
                             crop_inset=self.crop_inset)
        return path, snap

    def record(self, step: int, *, intent: str, action: dict[str, Any],
               expected_state: Any, before_state: Any, after_state: Any,
               gold_label: str, gold_source: str, label_note: str | None,
               before_path: Path, after_path: Path, before_snap: dict[str, Any],
               after_snap: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        if gold_label not in ("success", "no_effect", "unexpected"):
            raise ValueError(gold_label)
        sig = change_signals(before_path, after_path, before_snap, after_snap)
        pred = baseline_predictions(sig)
        rec: dict[str, Any] = {
            "schema_version": "outcome-step-v1",
            "run_id": self.run_id,
            "step": step,
            "timestamp": time.time(),
            "app": self.app,
            "process": before_snap["foreground"]["process"],
            "pid": before_snap["foreground"]["pid"],
            "intent": intent,
            "action": action,
            "expected_state": expected_state,
            "before_state": before_state,
            "after_state": after_state,
            "gold_label": gold_label,
            "gold_source": gold_source,
            "label_note": label_note,
            "before_image": before_path.name,
            "after_image": after_path.name,
            "before_image_sha256": sha256_file(before_path),
            "after_image_sha256": sha256_file(after_path),
            "capture_meta": {
                "window": before_snap["foreground"]["name"],
                "rect": before_snap["foreground"]["rect"],
                "image_size": before_snap["image_size"],
                "crop": before_snap["crop"],
                "before_nodes": before_snap["node_count"],
                "after_nodes": after_snap["node_count"],
                "before_truncated": bool(before_snap.get("truncated")),
                "after_truncated": bool(after_snap.get("truncated")),
                "snapshot_windows_before": [w["name"] for w in before_snap.get("windows", [])],
                "snapshot_windows_after": [w["name"] for w in after_snap.get("windows", [])],
            },
            "signals": sig,
            "baseline_predictions": pred,
        }
        if extra:
            rec.update(extra)
        (self.run_dir / f"step_{step:03d}_before.uia.json").write_text(
            json.dumps(before_snap, ensure_ascii=False, indent=1), encoding="utf-8")
        (self.run_dir / f"step_{step:03d}_after.uia.json").write_text(
            json.dumps(after_snap, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.steps_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.records.append(rec)
        return rec

    def finalize(self, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        csv_path = self.run_dir / "steps.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for r in self.records:
                s, bp, act = r["signals"], r["baseline_predictions"], r["action"]
                writer.writerow({
                    "step": r["step"], "intent": r["intent"], "action_type": act.get("type", ""),
                    "target": act.get("target", act.get("name", "")),
                    "expected_state": _json_text(r["expected_state"]),
                    "before_state": _json_text(r["before_state"]),
                    "after_state": _json_text(r["after_state"]),
                    "gold_label": r["gold_label"], "gold_source": r["gold_source"],
                    "label_note": r.get("label_note") or "",
                    "pixel_mean_abs": round(s["pixel_mean_abs"], 6),
                    "pixel_frac_gt10": round(s["pixel_frac_gt10"], 6),
                    "pixel_p99": s["pixel_p99"], "pixel_max": s["pixel_max"],
                    "uia_changed_any": s["uia_changed_any"],
                    "B0": bp["B0_pixel_any_tiny"], "B1": bp["B1_pixel_mean_gt_0.5"],
                    "B2": bp["B2_pixel_frac_gt10_gt_0.005"], "B3": bp["B3_uia_changed"],
                    "B4": bp["B4_pixel_frac_or_uia"],
                })
        summary: dict[str, Any] = {
            "schema_version": "outcome-run-v1", "run_id": self.run_id, "app": self.app,
            "total_steps": len(self.records),
            "labels": dict(Counter(r["gold_label"] for r in self.records)),
            "started": self.records[0]["timestamp"] if self.records else None,
            "finished": time.time(),
        }
        if self.records:
            summary["duration_s"] = round(summary["finished"] - self.records[0]["timestamp"], 2)
        if extra_meta:
            summary.update(extra_meta)
        (self.run_dir / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
