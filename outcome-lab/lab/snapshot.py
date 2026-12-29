"""Capture a screenshot plus a compact UIA state snapshot for one action step."""
from __future__ import annotations

import ctypes
import os
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

from PIL import ImageGrab
import uiautomation as auto

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

kernel32 = ctypes.windll.kernel32
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

# An allow-list is mandatory at collection time. These words are an extra
# warning layer so a newly opened login/payment/chat window aborts collection.
SENSITIVE_WORDS = (
    "密码", "password", "passwd", "登录", "login", "sign in", "sign-in",
    "支付", "付款", "结账", "checkout", "银行卡", "信用卡", "转账", "网银", "验证码",
    "微信", "wechat", "telegram", "whatsapp", "discord", "slack", "teams",
    "钉钉", "飞书", "聊天", "chat", "消息", "mail", "邮箱", "inbox", "bank", "wallet",
)


class CollectionGuardError(RuntimeError):
    """Raised when a window is not explicitly allowed or looks sensitive."""


def process_name(pid: int) -> str:
    if not pid:
        return ""
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(2048)
        size = wintypes.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
        return ""
    finally:
        kernel32.CloseHandle(handle)


def _rect(control: Any) -> list[int] | None:
    try:
        r = control.BoundingRectangle
        return [int(r.left), int(r.top), int(r.right), int(r.bottom)]
    except Exception:
        return None


def _visible_rect(rect: list[int] | None) -> bool:
    return bool(rect and rect[2] > rect[0] and rect[3] > rect[1])


def _safe_name(control: Any) -> str:
    try:
        return str(control.Name or "")
    except Exception:
        return ""


def foreground_info() -> dict[str, Any]:
    fg = auto.GetForegroundControl()
    pid = int(getattr(fg, "ProcessId", 0) or 0)
    return {
        "name": _safe_name(fg),
        "class": str(getattr(fg, "ClassName", "") or ""),
        "control_type": str(getattr(fg, "ControlTypeName", "") or ""),
        "pid": pid,
        "process": process_name(pid),
        "hwnd": int(getattr(fg, "NativeWindowHandle", 0) or 0),
        "rect": _rect(fg),
    }


def assert_allowed(
    fg: dict[str, Any],
    allowed_processes: set[str] | list[str],
    allowed_title_contains: str | list[str] | tuple[str, ...] | None = None,
) -> None:
    proc = (fg.get("process") or "").lower()
    allowed = {p.lower() for p in allowed_processes}
    if proc not in allowed:
        raise CollectionGuardError(f"foreground process {proc!r} is not in allow-list {sorted(allowed)}")
    name = (fg.get("name") or "").lower()
    if allowed_title_contains is not None:
        needles = [allowed_title_contains] if isinstance(allowed_title_contains, str) else list(allowed_title_contains)
        if not any(needle.lower() in name for needle in needles):
            raise CollectionGuardError(f"foreground title {name!r} does not match allowed titles {needles!r}")
    for word in SENSITIVE_WORDS:
        if word.lower() in name:
            raise CollectionGuardError(f"sensitive word {word!r} in foreground window title {name!r}")


def _value_of(control: Any) -> tuple[str | None, bool, int | None]:
    """Return (text, is_password, full_length) without touching password values."""
    ctype = str(getattr(control, "ControlTypeName", "") or "")
    if ctype not in ("DocumentControl", "EditControl", "ComboBoxControl", "SpinnerControl"):
        return None, False, None
    try:
        pattern = control.GetValuePattern()
    except Exception:
        return None, False, None
    try:
        password = bool(pattern.IsPassword)
    except Exception:
        password = bool(getattr(control, "IsPassword", False))
    if password:
        return None, True, None
    try:
        value = str(pattern.Value)
        return value[:4000], False, len(value)
    except Exception:
        return None, False, None


def _toggle_of(control: Any) -> int | None:
    ctype = str(getattr(control, "ControlTypeName", "") or "")
    if "Button" not in ctype and ctype not in ("CheckBoxControl", "RadioButtonControl"):
        return None
    try:
        state = int(control.GetTogglePattern().ToggleState)
        return state
    except Exception:
        return None


def _walk(control: Any, depth: int, max_depth: int, max_nodes: int, out: list[dict[str, Any]]) -> None:
    if len(out) >= max_nodes:
        return
    rect = _rect(control)
    node: dict[str, Any] = {
        "path": str(len(out)),
        "type": str(getattr(control, "ControlTypeName", "") or ""),
        "name": _safe_name(control),
        "automation_id": str(getattr(control, "AutomationId", "") or ""),
        "class": str(getattr(control, "ClassName", "") or ""),
        "rect": rect,
        "enabled": bool(getattr(control, "IsEnabled", False)),
        "offscreen": bool(getattr(control, "IsOffscreen", True)),
    }
    value, is_password, full_len = _value_of(control)
    if is_password:
        raise CollectionGuardError("a visible password field was encountered; collection aborted")
    if value is not None:
        node["value"] = value
        node["value_length"] = full_len
    toggle = _toggle_of(control)
    if toggle is not None:
        node["toggle_state"] = toggle
    out.append(node)
    if depth >= max_depth or len(out) >= max_nodes:
        return
    try:
        children = control.GetChildren()
    except Exception:
        children = []
    for child in children:
        if len(out) >= max_nodes:
            break
        _walk(child, depth + 1, max_depth, max_nodes, out)


def uia_state(control: Any | None = None, *, max_depth: int = 8, max_nodes: int = 360) -> dict[str, Any]:
    fg = auto.GetForegroundControl() if control is None else control
    nodes: list[dict[str, Any]] = []
    _walk(fg, 0, max_depth, max_nodes, nodes)
    focused = None
    try:
        ff = auto.GetFocusedControl()
        focused = {
            "name": _safe_name(ff), "type": str(getattr(ff, "ControlTypeName", "") or ""),
            "class": str(getattr(ff, "ClassName", "") or ""), "rect": _rect(ff),
        }
    except Exception:
        pass
    # Record the visible top-level window titles too; dialogs sometimes live in
    # a different top-level UIA node from the owner window.
    windows = []
    try:
        for win in auto.GetRootControl().GetChildren():
            r = _rect(win)
            if not _visible_rect(r):
                continue
            try:
                off = bool(win.IsOffscreen)
            except Exception:
                off = False
            if off:
                continue
            windows.append({
                "name": _safe_name(win), "class": str(getattr(win, "ClassName", "") or ""),
                "type": str(getattr(win, "ControlTypeName", "") or ""),
                "rect": r, "pid": int(getattr(win, "ProcessId", 0) or 0),
                "hwnd": int(getattr(win, "NativeWindowHandle", 0) or 0),
            })
            if len(windows) >= 40:
                break
    except Exception:
        pass
    pid = int(getattr(fg, "ProcessId", 0) or 0)
    return {
        "captured_at": time.time(),
        "foreground": {
            "name": _safe_name(fg), "class": str(getattr(fg, "ClassName", "") or ""),
            "type": str(getattr(fg, "ControlTypeName", "") or ""), "pid": pid,
            "process": process_name(pid), "hwnd": int(getattr(fg, "NativeWindowHandle", 0) or 0),
            "rect": _rect(fg),
        },
        "nodes": nodes,
        "node_count": len(nodes),
        "truncated": len(nodes) >= max_nodes,
        "focused": focused,
        "windows": windows,
    }


def capture_state(image_path: str | Path, *, allowed_processes: set[str] | list[str] | None = None,
                  allowed_title_contains: str | list[str] | tuple[str, ...] | None = None,
                  crop_to_foreground: bool = True, max_depth: int = 8,
                  max_nodes: int = 360,
                  crop_inset: tuple[int, int, int, int] = (0, 0, 0, 0)) -> dict[str, Any]:
    """Grab the allowed foreground window (cropped, never the rest of the desktop) plus UIA."""
    fg = foreground_info()
    if allowed_processes is not None:
        assert_allowed(fg, allowed_processes, allowed_title_contains)
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    image = ImageGrab.grab()
    fg_after = foreground_info()
    if fg_after.get("hwnd") != fg.get("hwnd") or fg_after.get("process") != fg.get("process"):
        raise CollectionGuardError("foreground window changed during capture; frame discarded")
    crop: list[int] | None = None
    if crop_to_foreground and fg.get("rect"):
        left, top, right, bottom = fg["rect"]
        left = max(0, min(image.width, int(left)))
        top = max(0, min(image.height, int(top)))
        right = max(0, min(image.width, int(right)))
        bottom = max(0, min(image.height, int(bottom)))
        if crop_inset != (0, 0, 0, 0):
            # Legacy windows include transparent shadow padding in their UIA rect.
            left, top, right, bottom = (
                left + crop_inset[0], top + crop_inset[1],
                right - crop_inset[2], bottom - crop_inset[3],
            )
        if right > left and bottom > top:
            crop = [left, top, right, bottom]
            image = image.crop((left, top, right, bottom))
    image.save(image_path, format="PNG")
    snapshot = uia_state(max_depth=max_depth, max_nodes=max_nodes)
    snapshot["image"] = str(image_path)
    snapshot["image_size"] = [int(image.width), int(image.height)]
    snapshot["crop"] = crop
    if allowed_processes is not None:
        allowed = {p.lower() for p in allowed_processes}
        needles = None if allowed_title_contains is None else (
            [allowed_title_contains] if isinstance(allowed_title_contains, str) else list(allowed_title_contains)
        )
        safe_windows = []
        for win in snapshot.get("windows", []):
            title = (win.get("name") or "").lower()
            if process_name(win.get("pid", 0)).lower() in allowed or (
                needles is not None and any(n.lower() in title for n in needles)
            ):
                safe_windows.append(win)
        snapshot["windows"] = safe_windows
    snapshot["capture_started_at"] = t0
    snapshot["capture_finished_at"] = time.time()
    return snapshot
