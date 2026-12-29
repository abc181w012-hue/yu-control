"""Training-free change detectors: screenshot deltas and UIA state deltas only."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def pixel_signals(before_path: str | Path, after_path: str | Path) -> dict[str, Any]:
    a = np.asarray(Image.open(before_path).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(after_path).convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return {
            "pixel_shape_match": False,
            "pixel_mean_abs": None,
            "pixel_frac_gt10": None,
            "pixel_p99": None,
            "pixel_max": None,
            "pixel_exact_same": False,
            "pixel_changed_pixels": None,
            "pixel_total_pixels": None,
        }
    d = np.abs(a - b)
    per_pixel = d.max(axis=2)
    return {
        "pixel_shape_match": True,
        "pixel_mean_abs": float(d.mean()),
        "pixel_frac_gt10": float((per_pixel > 10).mean()),
        "pixel_frac_gt30": float((per_pixel > 30).mean()),
        "pixel_p99": float(np.percentile(per_pixel, 99)),
        "pixel_max": int(per_pixel.max()),
        "pixel_exact_same": bool(per_pixel.max() == 0),
        "pixel_changed_pixels": int((per_pixel > 0).sum()),
        "pixel_total_pixels": int(per_pixel.size),
    }


def _uia_entry(node: dict[str, Any]) -> tuple[str, ...]:
    return (
        str(node.get("type", "")),
        str(node.get("automation_id", "")),
        str(node.get("class", "")),
        str(node.get("name", "")),
        str(node.get("value", "")),
        str(node.get("toggle_state", "")),
        str(node.get("enabled", "")),
        str(node.get("offscreen", "")),
    )


def uia_signals(before_snapshot: dict[str, Any], after_snapshot: dict[str, Any]) -> dict[str, Any]:
    b = Counter(_uia_entry(n) for n in before_snapshot.get("nodes", []))
    a = Counter(_uia_entry(n) for n in after_snapshot.get("nodes", []))
    removed = b - a
    added = a - b
    diff = []
    for entry, count in list(removed.items())[:12]:
        diff.append({"side": "before", "count": count, "entry": list(entry)})
    for entry, count in list(added.items())[:12]:
        diff.append({"side": "after", "count": count, "entry": list(entry)})
    return {
        "uia_changed_any": bool(removed or added),
        "uia_entries_removed": int(sum(removed.values())),
        "uia_entries_added": int(sum(added.values())),
        "uia_nodes_before": int(sum(b.values())),
        "uia_nodes_after": int(sum(a.values())),
        "uia_diff_preview": diff,
    }


def change_signals(before_image: str | Path, after_image: str | Path,
                   before_snapshot: dict[str, Any], after_snapshot: dict[str, Any]) -> dict[str, Any]:
    out = pixel_signals(before_image, after_image)
    out.update(uia_signals(before_snapshot, after_snapshot))
    return out


# These are deliberately simple, fixed, training-free rules. They predict
# "the step changed the UI", not whether the postcondition was actually met.
def baseline_predictions(signals: dict[str, Any]) -> dict[str, bool]:
    if not signals.get("pixel_shape_match", False):
        pixel_any = True
    else:
        pixel_any = not signals.get("pixel_exact_same", True)
    mean = signals.get("pixel_mean_abs") or 0.0
    frac = signals.get("pixel_frac_gt10") or 0.0
    uia = bool(signals.get("uia_changed_any"))
    return {
        "B0_pixel_any_tiny": bool(pixel_any),
        "B1_pixel_mean_gt_0.5": bool(mean > 0.5),
        "B2_pixel_frac_gt10_gt_0.005": bool(frac > 0.005),
        "B3_uia_changed": uia,
        "B4_pixel_frac_or_uia": bool(frac > 0.005 or uia),
    }
