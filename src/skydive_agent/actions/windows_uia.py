"""Windows UI Automation (UIA) cached tree grounding and direct pattern execution.

Runs COM queries on a dedicated STA background worker with timeout protection so hung
third-party windows cannot stall the fast-action loop. Maps physical screen centers
accurately against arbitrary monitor or active-window capture bounds, and exposes
direct Invoke/Value execution with automatic physical-coordinate fallback.
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import sys
import threading
from typing import Any

_INTERACTIVE_TYPES = {
    "Button", "Edit", "MenuItem", "TabItem", "CheckBox", "RadioButton", "ComboBox",
    "ListItem", "Hyperlink", "TreeItem", "Slider", "Spinner", "SplitButton",
}

_CONTROL_TYPE_ID_TO_NAME: dict[int, str] = {
    50000: "Button",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50007: "ListItem",
    50011: "MenuItem",
    50013: "RadioButton",
    50015: "Slider",
    50016: "Spinner",
    50019: "TabItem",
    50024: "TreeItem",
    50031: "SplitButton",
}

# Standard UIAutomationClient.h property & tree-scope IDs
_UIA_BOUNDING_RECT_PROP = 30001
_UIA_CONTROL_TYPE_PROP = 30003
_UIA_NAME_PROP = 30005
_UIA_IS_ENABLED_PROP = 30010
_UIA_AUTOMATION_ID_PROP = 30011
_UIA_IS_OFFSCREEN_PROP = 30022
_TREESCOPE_CHILDREN = 2

_STA_LOCK = threading.Lock()
_STA_POOL: concurrent.futures.ThreadPoolExecutor | None = None
_STA_TLS = threading.local()

_SNAPSHOT_LOCK = threading.Lock()
_LATEST_SNAPSHOT: dict[int, dict[str, Any]] = {}


def _ensure_sta_initialized() -> None:
    if sys.platform == "win32" and not getattr(_STA_TLS, "co_init", False):
        try:
            ctypes.windll.ole32.CoInitialize(None)  # type: ignore[attr-defined]
        except Exception:
            pass
        try:
            import uiautomation  # type: ignore[import-not-found] # noqa: F401
        except Exception:
            pass
        _STA_TLS.co_init = True


def _run_in_sta(fn: Any, *args: Any, timeout_ms: int = 150, **kwargs: Any) -> Any:
    global _STA_POOL
    if sys.platform != "win32":
        return fn(*args, **kwargs)
    cold = False
    with _STA_LOCK:
        if _STA_POOL is None:
            _STA_POOL = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="yu-uia-sta",
            )
            cold = True
        pool = _STA_POOL

    def _wrapped() -> Any:
        _ensure_sta_initialized()
        return fn(*args, **kwargs)

    fut = pool.submit(_wrapped)
    eff_ms = max(timeout_ms, 2000) if cold else timeout_ms
    timeout_s = max(0.02, float(eff_ms) / 1000.0)
    return fut.result(timeout=timeout_s)


def store_uia_snapshot(indexed_elements: dict[int, dict[str, Any]]) -> None:
    with _SNAPSHOT_LOCK:
        _LATEST_SNAPSHOT.clear()
        _LATEST_SNAPSHOT.update(indexed_elements)


def get_uia_snapshot_entry(element_id: int) -> dict[str, Any] | None:
    with _SNAPSHOT_LOCK:
        entry = _LATEST_SNAPSHOT.get(int(element_id))
        return dict(entry) if entry is not None else None


def format_uia_elements(
    elements: list[dict[str, Any]],
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    max_elements: int = 24,
    bounds: tuple[int, int, int, int] | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
    store_snapshot: bool = False,
) -> str:
    origin_x = 0.0
    origin_y = 0.0
    crop_w: float | None = None
    crop_h: float | None = None
    sx = scale_x
    sy = scale_y
    if bounds is not None and len(bounds) == 4 and bounds[2] > 0 and bounds[3] > 0:
        origin_x = float(bounds[0])
        origin_y = float(bounds[1])
        crop_w = float(bounds[2])
        crop_h = float(bounds[3])
        if frame_width and frame_width > 0:
            sx = float(frame_width) / crop_w
        if frame_height and frame_height > 0:
            sy = float(frame_height) / crop_h

    lines: list[str] = []
    snap: dict[int, dict[str, Any]] = {}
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
            raw_cx = float(el.get("cx", 0))
            raw_cy = float(el.get("cy", 0))
        except (TypeError, ValueError):
            continue
        if crop_w is not None and crop_h is not None:
            rel_x = raw_cx - origin_x
            rel_y = raw_cy - origin_y
            if rel_x < 0.0 or rel_y < 0.0 or rel_x >= crop_w or rel_y >= crop_h:
                continue
        else:
            rel_x = raw_cx
            rel_y = raw_cy
        cx = int(round(rel_x * sx))
        cy = int(round(rel_y * sy))
        if frame_width and frame_width > 0:
            cx = max(0, min(frame_width - 1, cx))
        if frame_height and frame_height > 0:
            cy = max(0, min(frame_height - 1, cy))
        idx = len(lines) + 1
        extra = []
        if el.get("automation_id"):
            extra.append(f"id={str(el['automation_id'])[:24]}")
        if el.get("enabled") is False:
            extra.append("disabled")
        suffix = (" " + " ".join(extra)) if extra else ""
        lines.append(f"{idx}. {ctype} {name!r} @({cx},{cy}){suffix}")
        if store_snapshot:
            snap[idx] = {
                "index": idx,
                "type": ctype,
                "name": str(el.get("name") or "").strip(),
                "automation_id": str(el.get("automation_id") or ""),
                "screen_cx": int(round(raw_cx)),
                "screen_cy": int(round(raw_cy)),
                "frame_cx": cx,
                "frame_cy": cy,
                "enabled": bool(el.get("enabled", True)),
                "control": el.get("control"),
                "raw_element": el.get("raw_element"),
            }
    if store_snapshot:
        store_uia_snapshot(snap)
    return "\n".join(lines)


def _extract_cached_rect(raw_el: Any) -> tuple[int, int, int, int] | None:
    try:
        rc = raw_el.CurrentBoundingRectangle if not hasattr(raw_el, "CachedBoundingRectangle") else raw_el.CachedBoundingRectangle
        left = int(rc.left)
        top = int(rc.top)
        right = int(rc.right)
        bottom = int(rc.bottom)
        return (left, top, right - left, bottom - top)
    except Exception:
        return None


def _capture_via_cache_request(auto: Any, root: Any, *, max_depth: int, limit: int) -> list[dict[str, Any]] | None:
    """Batch-fetch UIA element attributes per tree level via COM IUIAutomationCacheRequest."""
    client_cls = getattr(auto, "_AutomationClient", None)
    raw_root = getattr(root, "Element", None)
    if client_cls is None or raw_root is None:
        return None
    try:
        uia = client_cls.instance().IUIAutomation
        cache_req = uia.CreateCacheRequest()
        for pid in (
            _UIA_CONTROL_TYPE_PROP,
            _UIA_NAME_PROP,
            _UIA_AUTOMATION_ID_PROP,
            _UIA_BOUNDING_RECT_PROP,
            _UIA_IS_ENABLED_PROP,
            _UIA_IS_OFFSCREEN_PROP,
        ):
            cache_req.AddProperty(pid)
        true_cond = uia.CreateTrueCondition()
    except Exception:
        return None

    out: list[dict[str, Any]] = []

    def _walk_cached(parent_el: Any, depth: int) -> None:
        if len(out) >= limit * 2 or depth > max_depth:
            return
        try:
            arr = parent_el.FindAllBuildCache(_TREESCOPE_CHILDREN, true_cond, cache_req)
            count = int(arr.Length) if arr is not None else 0
        except Exception:
            return
        cap = min(count, 80)
        for i in range(cap):
            if len(out) >= limit * 2:
                return
            try:
                el = arr.GetElement(i)
                ctype_id = int(el.CachedControlType)
                ctype = _CONTROL_TYPE_ID_TO_NAME.get(ctype_id, "")
                name = str(el.CachedName or "").strip()
                rect = _extract_cached_rect(el)
                if ctype in _INTERACTIVE_TYPES and name and rect is not None:
                    left, top, w, h = rect
                    offscreen = False
                    try:
                        offscreen = bool(el.CachedIsOffscreen)
                    except Exception:
                        offscreen = False
                    if not offscreen and w > 2 and h > 2:
                        out.append({
                            "type": ctype,
                            "name": name,
                            "automation_id": str(el.CachedAutomationId or ""),
                            "cx": int(left + w / 2),
                            "cy": int(top + h / 2),
                            "enabled": bool(el.CachedIsEnabled),
                            "interactive": True,
                            "raw_element": el,
                        })
                if depth < max_depth:
                    _walk_cached(el, depth + 1)
            except Exception:
                continue

    _walk_cached(raw_root, 1)
    return out


def _walk(ctrl: Any, auto: Any, out: list[dict[str, Any]], depth: int, max_depth: int, limit: int) -> None:
    if len(out) >= limit * 2 or depth > max_depth:
        return
    try:
        children = list(ctrl.GetChildren())
    except Exception:
        children = []
    for child in children[:80]:
        if len(out) >= limit * 2:
            return
        try:
            rect = child.BoundingRectangle
            ctype = str(child.ControlTypeName or "")
            if ctype.endswith("Control") and ctype[:-7] in _INTERACTIVE_TYPES:
                ctype = ctype[:-7]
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
                    "control": child,
                })
            if depth < max_depth:
                _walk(child, auto, out, depth + 1, max_depth, limit)
        except Exception:
            continue


def _capture_foreground_sync(max_depth: int, limit: int) -> list[dict[str, Any]]:
    try:
        import uiautomation as auto  # type: ignore[import-not-found]
    except Exception:
        return []
    try:
        root = auto.GetForegroundControl()
        if root is None:
            return []
        cached = _capture_via_cache_request(auto, root, max_depth=max_depth, limit=limit)
        if cached is not None:
            return cached[:limit]
        out: list[dict[str, Any]] = []
        _walk(root, auto, out, 0, max_depth, limit)
        return out[:limit]
    except Exception:
        return []


def capture_foreground_elements(
    max_depth: int = 10,
    limit: int = 60,
    *,
    timeout_ms: int = 150,
) -> list[dict[str, Any]]:
    if sys.platform != "win32":
        return []
    try:
        return _run_in_sta(_capture_foreground_sync, max_depth, limit, timeout_ms=timeout_ms)
    except Exception:
        return []


def uia_context_text(
    frame_width: int,
    frame_height: int,
    *,
    bounds: tuple[int, int, int, int] | None = None,
    max_elements: int = 24,
    max_depth: int = 10,
    timeout_ms: int = 150,
) -> str:
    """Return compact UIA hint lines in screenshot pixel coordinates, or '' when unavailable."""
    if sys.platform != "win32" or frame_width <= 0 or frame_height <= 0:
        return ""
    elements = capture_foreground_elements(
        max_depth=max_depth,
        limit=max(48, max_elements * 3),
        timeout_ms=timeout_ms,
    )
    if not elements:
        store_uia_snapshot({})
        return ""
    use_bounds = bounds
    if use_bounds is None or len(use_bounds) != 4 or use_bounds[2] <= 0 or use_bounds[3] <= 0:
        try:
            from .windows_executor import get_windows_primary_bounds

            use_bounds = get_windows_primary_bounds()
        except Exception:
            use_bounds = (0, 0, frame_width, frame_height)
    return format_uia_elements(
        elements,
        max_elements=max_elements,
        bounds=use_bounds,
        frame_width=frame_width,
        frame_height=frame_height,
        store_snapshot=True,
    )


def _resolve_control_for_entry(entry: dict[str, Any]) -> Any:
    ctrl = entry.get("control")
    if ctrl is not None:
        return ctrl
    raw_el = entry.get("raw_element")
    try:
        import uiautomation as auto  # type: ignore[import-not-found]
    except Exception:
        return None
    if raw_el is not None:
        create_fn = getattr(getattr(auto, "Control", None), "CreateControlFromElement", None)
        if callable(create_fn):
            try:
                return create_fn(raw_el)
            except Exception:
                pass
    # Re-locate in foreground window by AutomationId or (type, name) when cached handle went stale
    try:
        root = auto.GetForegroundControl()
        if root is None:
            return None
        want_aid = str(entry.get("automation_id") or "")
        want_name = str(entry.get("name") or "")
        want_type = str(entry.get("type") or "")
        found: list[dict[str, Any]] = []
        _walk(root, auto, found, 0, 8, 80)
        for item in found:
            if want_aid and item.get("automation_id") == want_aid:
                return item.get("control")
            if want_name and item.get("name") == want_name and (not want_type or item.get("type") == want_type):
                return item.get("control")
    except Exception:
        return None
    return None


def _try_invoke_control(ctrl: Any) -> bool:
    if ctrl is None:
        return False
    for getter_name, method_name in (
        ("GetInvokePattern", "Invoke"),
        ("GetTogglePattern", "Toggle"),
        ("GetSelectionItemPattern", "Select"),
        ("GetLegacyIAccessiblePattern", "DoDefaultAction"),
    ):
        getter = getattr(ctrl, getter_name, None)
        if callable(getter):
            try:
                pat = getter()
                fn = getattr(pat, method_name, None)
                if pat is not None and callable(fn):
                    fn()
                    return True
            except Exception:
                continue
    direct_invoke = getattr(ctrl, "Invoke", None)
    if callable(direct_invoke):
        try:
            direct_invoke()
            return True
        except Exception:
            pass
    return False


def _try_set_value_control(ctrl: Any, text: str) -> bool:
    if ctrl is None:
        return False
    focus_fn = getattr(ctrl, "SetFocus", None)
    if callable(focus_fn):
        try:
            focus_fn()
        except Exception:
            pass
    getter = getattr(ctrl, "GetValuePattern", None)
    if callable(getter):
        try:
            pat = getter()
            is_ro = bool(getattr(pat, "IsReadOnly", False))
            set_fn = getattr(pat, "SetValue", None)
            if pat is not None and not is_ro and callable(set_fn):
                set_fn(text)
                return True
        except Exception:
            pass
    direct_set = getattr(ctrl, "SetValue", None)
    if callable(direct_set):
        try:
            direct_set(text)
            return True
        except Exception:
            pass
    return False


def _execute_uia_action_sync(verb: str, entry: dict[str, Any], text: str) -> dict[str, Any]:
    screen_pt = (int(entry["screen_cx"]), int(entry["screen_cy"]))
    ctrl = _resolve_control_for_entry(entry)
    v = verb.lower()
    if v == "click_element":
        if _try_invoke_control(ctrl):
            return {"mode": "native", "screen_pt": screen_pt}
        return {"mode": "fallback_click", "screen_pt": screen_pt}
    if v == "set_text":
        if _try_set_value_control(ctrl, text):
            return {"mode": "native", "screen_pt": screen_pt}
        return {"mode": "fallback_type", "screen_pt": screen_pt}
    raise ValueError(f"Unsupported UIA action verb: {verb!r}")


def execute_uia_action(
    verb: str,
    element_id: int,
    text: str = "",
    *,
    timeout_ms: int = 400,
) -> dict[str, Any]:
    """Execute `click_element` or `set_text` on a snapshot element, returning native or fallback info."""
    entry = get_uia_snapshot_entry(int(element_id))
    if entry is None:
        raise ValueError(f"UIA element #{element_id} is not present in the active UIA snapshot")
    screen_pt = (int(entry["screen_cx"]), int(entry["screen_cy"]))
    try:
        return _run_in_sta(_execute_uia_action_sync, verb, entry, text, timeout_ms=timeout_ms)
    except Exception:
        fb = "fallback_click" if verb.lower() == "click_element" else "fallback_type"
        return {"mode": fb, "screen_pt": screen_pt}
