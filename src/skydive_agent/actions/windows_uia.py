"""Lightweight Windows UI Automation (UIA) grounding hints for fast action prompts.

Uses the optional `uiautomation` package (COM via comtypes). When it is unavailable, callers
silently fall back to pure vision coordinates. Elements are returned as compact text lines
with centers converted from screen coordinates into the attached screenshot's pixel space.
"""
from __future__ import annotations

import sys
from typing import Any

_INTERACTIVE_TYPES = {
    "Button", "Edit", "MenuItem", "TabItem", "CheckBox", "RadioButton", "ComboBox",
    "ListItem", "Hyperlink", "TreeItem", "Slider", "Spinner", "SplitButton",
}


def format_uia_elements(
    elements: list[dict[str, Any]],
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    max_elements: int = 24,
) -> str:
    lines: list[str] = []
    for el in elements:
        if len(lines) >= max_elements:
            break
        name = str(el.get("name") or "").strip().replace("\n", " ")[:48]
        if not name:
            continue
        ctype = str(el.get("type") or "Control")
        if ctype not in _INTERACTIVE_TYPES and not el.get("interactive"):
            continue
        try:
            cx = int(round(float(el.get("cx", 0)) * scale_x))
            cy = int(round(float(el.get("cy", 0)) * scale_y))
        except (TypeError, ValueError):
            continue
        extra = []
        if el.get("automation_id"):
            extra.append(f"id={str(el['automation_id'])[:24]}")
        if el.get("enabled") is False:
            extra.append("disabled")
        suffix = (" " + " ".join(extra)) if extra else ""
        lines.append(f"{len(lines) + 1}. {ctype} {name!r} @({cx},{cy}){suffix}")
    return "\n".join(lines)


def _walk(ctrl: Any, auto: Any, out: list[dict[str, Any]], depth: int, max_depth: int, limit: int) -> None:
    if len(out) >= limit * 2 or depth > max_depth:
        return
    try:
        children = list(ctrl.GetChildren())
    except Exception:
        children = []
    for child in children[:60]:
        try:
            rect = child.BoundingRectangle
            ctype = str(child.ControlTypeName or "")
            name = str(child.Name or "").strip()
            w = int(rect.right - rect.left)
            h = int(rect.bottom - rect.top)
            interactive = ctype in _INTERACTIVE_TYPES
            if interactive and name and w > 2 and h > 2:
                out.append({
                    "type": ctype,
                    "name": name,
                    "automation_id": str(getattr(child, "AutomationId", "") or ""),
                    "cx": int((rect.left + rect.right) / 2),
                    "cy": int((rect.top + rect.bottom) / 2),
                    "enabled": bool(getattr(child, "IsEnabled", True)),
                    "interactive": True,
                })
            _walk(child, auto, out, depth + 1, max_depth, limit)
        except Exception:
            continue


def capture_foreground_elements(max_depth: int = 4, limit: int = 60) -> list[dict[str, Any]]:
    if sys.platform != "win32":
        return []
    try:
        import uiautomation as auto  # type: ignore[import-not-found]
    except Exception:
        return []
    try:
        root = auto.GetForegroundControl()
        if root is None:
            return []
        out: list[dict[str, Any]] = []
        _walk(root, auto, out, 0, max_depth, limit)
        return out[:limit]
    except Exception:
        return []


def uia_context_text(
    frame_width: int,
    frame_height: int,
    *,
    max_elements: int = 24,
) -> str:
    """Return compact UIA hint lines in screenshot pixel coordinates, or '' when unavailable."""
    if sys.platform != "win32" or frame_width <= 0 or frame_height <= 0:
        return ""
    elements = capture_foreground_elements(limit=max_elements * 2)
    if not elements:
        return ""
    try:
        from .windows_executor import get_windows_primary_bounds

        _, _, sw, sh = get_windows_primary_bounds()
        sx = frame_width / float(max(1, sw))
        sy = frame_height / float(max(1, sh))
    except Exception:
        sx = sy = 1.0
    return format_uia_elements(elements, scale_x=sx, scale_y=sy, max_elements=max_elements)
