"""Native Windows 10/11 executor (`WindowsExecutor`) and GDI/MSS screen capture.

Zero mandatory extra C extensions beyond standard Python `ctypes` (`user32`, `gdi32`, `shcore`) + `Pillow`:
  - Per-Monitor DPI Awareness v2 (`SetProcessDpiAwarenessContext`) so 125%/150%/200% displays have 0px drift
  - Fast GDI `BitBlt` + `CreateDIBSection` capture (with optional `mss` fast path when installed)
  - 64-bit safe Win32 `SendInput` mouse & keyboard injection (virtual-desktop multi-monitor normalized 0..65535)
  - Direct UTF-16LE `KEYEVENTF_UNICODE` text injection (Chinese/CJK, emoji surrogate pairs, and code symbols)
  - Cross-platform shortcut normalization (`cmd+c` -> `ctrl+c` on Windows) with guaranteed modifier release
  - Start Menu `.lnk` + Program Files + URI scheme app launcher (`open_app`, `open_url`)
"""
from __future__ import annotations

import asyncio
import ctypes
import io
import math
import os
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

from PIL import Image

from ..types import ActionCommand, ActionResult, ScreenFrame

SYNTHETIC_WIN_TAG = 0x534B5944  # "SKYD"
_LAST_SYNTHETIC_ESC_AT: float = 0.0

# Win32 constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

SM_CXSCREEN = 0
SM_CYSCREEN = 1
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

SRCCOPY = 0x00CC0020
CAPTUREBLT = 0x40000000
DIB_RGB_COLORS = 0
BI_RGB = 0

WHEEL_DELTA = 120
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

WINDOWS_VK: dict[str, int] = {
    "backspace": 0x08,
    "bksp": 0x08,
    "tab": 0x09,
    "clear": 0x0C,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "opt": 0x12,
    "option": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "spacebar": 0x20,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdn": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "arrowleft": 0x25,
    "up": 0x26,
    "arrowup": 0x26,
    "right": 0x27,
    "arrowright": 0x27,
    "down": 0x28,
    "arrowdown": 0x28,
    "printscreen": 0x2C,
    "insert": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "forwarddelete": 0x2E,
    "win": 0x5B,
    "lwin": 0x5B,
    "super": 0x5B,
    "meta": 0x5B,
    "apps": 0x5D,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
    "volume_mute": 0xAD,
    "mute": 0xAD,
    "volume_down": 0xAE,
    "volumedown": 0xAE,
    "volume_up": 0xAF,
    "volumeup": 0xAF,
    "media_next": 0xB0,
    "media_prev": 0xB1,
    "media_stop": 0xB2,
    "play_pause": 0xB3,
    "media_play_pause": 0xB3,
    ";": 0xBA,
    "=": 0xBB,
    "+": 0xBB,
    ",": 0xBC,
    "-": 0xBD,
    ".": 0xBE,
    "/": 0xBF,
    "`": 0xC0,
    "[": 0xDB,
    "\\": 0xDC,
    "]": 0xDD,
    "'": 0xDE,
}

EXTENDED_VKS = {
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D,
}

WINDOWS_APP_ALIASES: dict[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "谷歌浏览器": "chrome",
    "浏览器": "msedge",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "firefox": "firefox",
    "notepad": "notepad.exe",
    "记事本": "notepad.exe",
    "备忘录": "notepad.exe",
    "notes": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "计算器": "calc.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "画图": "mspaint.exe",
    "画板": "mspaint.exe",
    "白板": "mspaint.exe",
    "freeform": "mspaint.exe",
    "explorer": "explorer.exe",
    "finder": "explorer.exe",
    "访达": "explorer.exe",
    "文件资源管理器": "explorer.exe",
    "文件管理器": "explorer.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "powershell": "powershell.exe",
    "terminal": "wt.exe",
    "windows terminal": "wt.exe",
    "终端": "wt.exe",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "code": "code",
    "task manager": "taskmgr.exe",
    "任务管理器": "taskmgr.exe",
    "settings": "ms-settings:",
    "system settings": "ms-settings:",
    "系统设置": "ms-settings:",
    "设置": "ms-settings:",
    "control panel": "control.exe",
    "控制面板": "control.exe",
    "wechat": "WeChat",
    "微信": "WeChat",
    "qq": "QQ",
    "feishu": "Feishu",
    "lark": "Feishu",
    "飞书": "Feishu",
    "dingtalk": "DingTalk",
    "钉钉": "DingTalk",
    "网易云音乐": "cloudmusic",
    "netease music": "cloudmusic",
    "wps": "WPS Office",
    "wps office": "WPS Office",
    "word": "winword.exe",
    "excel": "excel.exe",
    "powerpoint": "powerpnt.exe",
    "ppt": "powerpnt.exe",
    "剪映专业版": "JianyingPro",
    "剪映": "JianyingPro",
    "capcut": "JianyingPro",
}

# Candidate executable names, common relative Program Files paths, and shortcut stems for popular Windows apps
_WINDOWS_APP_CANDIDATES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "wechat": (
        ("Weixin.exe", "WeChat.exe", "微信", "Weixin", "WeChat"),
        (
            r"Tencent\Weixin\Weixin.exe",
            r"Tencent\WeChat\WeChat.exe",
        ),
    ),
    "weixin": (
        ("Weixin.exe", "WeChat.exe", "微信", "Weixin", "WeChat"),
        (
            r"Tencent\Weixin\Weixin.exe",
            r"Tencent\WeChat\WeChat.exe",
        ),
    ),
    "微信": (
        ("Weixin.exe", "WeChat.exe", "微信", "Weixin", "WeChat"),
        (
            r"Tencent\Weixin\Weixin.exe",
            r"Tencent\WeChat\WeChat.exe",
        ),
    ),
    "qq": (
        ("QQ.exe", "QQScLauncher.exe", "QQ"),
        (
            r"Tencent\QQNT\QQ.exe",
            r"Tencent\QQ\Bin\QQScLauncher.exe",
        ),
    ),
    "wps": (
        ("ksolaunch.exe", "wps.exe", "WPS Office", "WPS"),
        (
            r"Kingsoft\WPS Office\ksolaunch.exe",
        ),
    ),
    "wps office": (
        ("ksolaunch.exe", "wps.exe", "WPS Office", "WPS"),
        (
            r"Kingsoft\WPS Office\ksolaunch.exe",
        ),
    ),
    "feishu": (
        ("Feishu.exe", "Lark.exe", "飞书", "Feishu"),
        (
            r"Feishu\Feishu.exe",
        ),
    ),
    "dingtalk": (
        ("DingTalkLauncher.exe", "DingTalk.exe", "钉钉", "DingTalk"),
        (
            r"DingDing\DingtalkLauncher.exe",
        ),
    ),
}

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32),
        ("dy", ctypes.c_int32),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("u", _INPUT_UNION),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", ctypes.c_uint32)]


class _TOKEN_MANDATORY_LABEL(ctypes.Structure):
    _fields_ = [("Label", _SID_AND_ATTRIBUTES)]


class WindowsUIPIError(RuntimeError):
    """Raised before calling `SendInput` when Windows UIPI would silently drop input to a higher-integrity window."""


PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TOKEN_INFORMATION_INTEGRITY_LEVEL = 25
TOKEN_INFORMATION_UIACCESS = 26
GA_ROOT = 2
ERROR_ACCESS_DENIED = 5
SECURITY_MANDATORY_LOW_RID = 0x1000
SECURITY_MANDATORY_MEDIUM_RID = 0x2000
SECURITY_MANDATORY_HIGH_RID = 0x3000
SECURITY_MANDATORY_SYSTEM_RID = 0x4000


def _integrity_label(rid: int | None) -> str:
    if rid is None:
        return "Unknown"
    if rid >= SECURITY_MANDATORY_SYSTEM_RID:
        return f"System ({rid})"
    if rid >= SECURITY_MANDATORY_HIGH_RID:
        return f"High/Admin ({rid})"
    if rid >= SECURITY_MANDATORY_MEDIUM_RID:
        return f"Medium ({rid})"
    if rid >= SECURITY_MANDATORY_LOW_RID:
        return f"Low ({rid})"
    return f"Untrusted ({rid})"


_UIPI_DLL_CACHE: tuple[Any, Any, Any, Any] | None = None


def _configure_uipi_dll_prototypes(kernel32: Any, advapi32: Any, user32: Any, shell32: Any) -> None:
    """Declare explicit 64-bit safe argtypes/restype on private WinDLL instances (Issue #24)."""
    if hasattr(kernel32, "GetCurrentProcess"):
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    if hasattr(kernel32, "OpenProcess"):
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
    if hasattr(kernel32, "CloseHandle"):
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
    if hasattr(kernel32, "QueryFullProcessImageNameW"):
        kernel32.QueryFullProcessImageNameW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        kernel32.QueryFullProcessImageNameW.restype = ctypes.c_int

    if hasattr(advapi32, "OpenProcessToken"):
        advapi32.OpenProcessToken.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        advapi32.OpenProcessToken.restype = ctypes.c_int
    if hasattr(advapi32, "GetTokenInformation"):
        advapi32.GetTokenInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        advapi32.GetTokenInformation.restype = ctypes.c_int
    if hasattr(advapi32, "GetSidSubAuthorityCount"):
        advapi32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
        advapi32.GetSidSubAuthorityCount.restype = ctypes.c_void_p
    if hasattr(advapi32, "GetSidSubAuthority"):
        advapi32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        advapi32.GetSidSubAuthority.restype = ctypes.c_void_p

    if hasattr(user32, "WindowFromPoint"):
        user32.WindowFromPoint.argtypes = [_POINT]
        user32.WindowFromPoint.restype = ctypes.c_void_p
    if hasattr(user32, "GetForegroundWindow"):
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = ctypes.c_void_p
    if hasattr(user32, "GetAncestor"):
        user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        user32.GetAncestor.restype = ctypes.c_void_p
    if hasattr(user32, "GetWindowThreadProcessId"):
        user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        user32.GetWindowThreadProcessId.restype = ctypes.c_uint32
    if hasattr(user32, "GetWindowTextW"):
        user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int

    if hasattr(shell32, "ShellExecuteW"):
        shell32.ShellExecuteW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_int,
        ]
        shell32.ShellExecuteW.restype = ctypes.c_void_p


def _get_uipi_dlls() -> tuple[Any, Any, Any, Any, bool]:
    """Return `(kernel32, advapi32, user32, shell32, use_ctypes_last_error)`.

    On real Windows, lazily creates private `ctypes.WinDLL(..., use_last_error=True)`
    instances with explicit 64-bit safe `argtypes`/`restype` so `HANDLE`/`HWND`/`PSID`
    pointers are never truncated to 32-bit `c_int`. In unit tests where `ctypes.windll`
    is monkeypatched to a fake object, transparently uses that fake object.
    """
    global _UIPI_DLL_CACHE
    windll = getattr(ctypes, "windll", None)
    win_dll_cls = getattr(ctypes, "WinDLL", None)
    lib_loader_cls = getattr(ctypes, "LibraryLoader", None)
    is_real_windll = (
        win_dll_cls is not None
        and lib_loader_cls is not None
        and isinstance(windll, lib_loader_cls)
    )
    if is_real_windll:
        if _UIPI_DLL_CACHE is None:
            k32 = win_dll_cls("kernel32", use_last_error=True)
            a32 = win_dll_cls("advapi32", use_last_error=True)
            u32 = win_dll_cls("user32", use_last_error=True)
            s32 = win_dll_cls("shell32", use_last_error=True)
            _configure_uipi_dll_prototypes(k32, a32, u32, s32)
            _UIPI_DLL_CACHE = (k32, a32, u32, s32)
        k32, a32, u32, s32 = _UIPI_DLL_CACHE
        return (k32, a32, u32, s32, True)

    return (
        getattr(windll, "kernel32", None),
        getattr(windll, "advapi32", None),
        getattr(windll, "user32", None),
        getattr(windll, "shell32", None),
        False,
    )


def _last_win32_error(kernel32: Any, use_ctypes_last_error: bool, default: int = 0) -> int:
    if use_ctypes_last_error and hasattr(ctypes, "get_last_error"):
        return int(ctypes.get_last_error())
    if kernel32 is not None and hasattr(kernel32, "GetLastError"):
        return int(kernel32.GetLastError())
    return default


def _read_token_integrity_and_uiaccess(
    token_handle: int,
    *,
    kernel32: Any = None,
    advapi32: Any = None,
    use_ctypes_last_error: bool | None = None,
) -> tuple[int | None, bool, int]:
    """Return `(integrity_rid, uiaccess, last_error)` for an open Win32 process token."""
    if kernel32 is None or advapi32 is None or use_ctypes_last_error is None:
        k32, a32, _, _, use_le = _get_uipi_dlls()
        kernel32 = k32 if kernel32 is None else kernel32
        advapi32 = a32 if advapi32 is None else advapi32
        use_ctypes_last_error = use_le if use_ctypes_last_error is None else use_ctypes_last_error
    if advapi32 is None or kernel32 is None or not hasattr(advapi32, "GetTokenInformation"):
        return (None, False, 0)

    rid: int | None = None
    uiaccess = False
    needed = ctypes.c_uint32(0)
    advapi32.GetTokenInformation(token_handle, TOKEN_INFORMATION_INTEGRITY_LEVEL, None, 0, ctypes.byref(needed))
    if needed.value > 0:
        buf = ctypes.create_string_buffer(needed.value)
        ok = advapi32.GetTokenInformation(token_handle, TOKEN_INFORMATION_INTEGRITY_LEVEL, buf, needed.value, ctypes.byref(needed))
        if ok:
            label = ctypes.cast(buf, ctypes.POINTER(_TOKEN_MANDATORY_LABEL)).contents
            sid_ptr = label.Label.Sid
            if sid_ptr and hasattr(advapi32, "GetSidSubAuthorityCount") and hasattr(advapi32, "GetSidSubAuthority"):
                cnt_ptr = advapi32.GetSidSubAuthorityCount(sid_ptr)
                if cnt_ptr:
                    cnt = ctypes.cast(cnt_ptr, ctypes.POINTER(ctypes.c_ubyte)).contents.value
                    if cnt > 0:
                        rid_ptr = advapi32.GetSidSubAuthority(sid_ptr, cnt - 1)
                        if rid_ptr:
                            rid = int(ctypes.cast(rid_ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value)
        else:
            err = _last_win32_error(kernel32, use_ctypes_last_error, 0)
            if err:
                return (None, False, err)
    else:
        err = _last_win32_error(kernel32, use_ctypes_last_error, 0)
        if err:
            return (None, False, err)

    ui_val = ctypes.c_uint32(0)
    ui_len = ctypes.c_uint32(ctypes.sizeof(ui_val))
    if advapi32.GetTokenInformation(
        token_handle,
        TOKEN_INFORMATION_UIACCESS,
        ctypes.byref(ui_val),
        ui_len,
        ctypes.byref(ui_len),
    ):
        uiaccess = bool(ui_val.value)
    return (rid, uiaccess, 0)


def get_process_integrity_info(pid: int | None = None) -> tuple[int | None, bool, int, str]:
    """Return `(integrity_rid, uiaccess, win32_err, exe_basename)` for `pid` (or current process when `pid is None`)."""
    if sys.platform != "win32":
        return (None, False, 0, "")
    kernel32, advapi32, _, _, use_le = _get_uipi_dlls()
    if kernel32 is None or advapi32 is None:
        return (None, False, 0, "")
    if not all(hasattr(kernel32, fn) for fn in ("OpenProcess", "CloseHandle", "GetCurrentProcess")) or not hasattr(advapi32, "OpenProcessToken"):
        return (None, False, 0, "")

    close_proc = False
    if pid is None:
        hproc = kernel32.GetCurrentProcess()
    else:
        hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not hproc:
            err = _last_win32_error(kernel32, use_le, ERROR_ACCESS_DENIED)
            return (None, False, err, "")
        close_proc = True

    exe_name = ""
    htok = ctypes.c_void_p(0)
    try:
        if hasattr(kernel32, "QueryFullProcessImageNameW"):
            buf_len = ctypes.c_uint32(260)
            name_buf = ctypes.create_unicode_buffer(260)
            if kernel32.QueryFullProcessImageNameW(hproc, 0, name_buf, ctypes.byref(buf_len)):
                raw_path = name_buf.value.strip()
                if raw_path:
                    exe_name = raw_path.replace("\\", "/").rsplit("/", 1)[-1]
        if not advapi32.OpenProcessToken(hproc, TOKEN_QUERY, ctypes.byref(htok)):
            err = _last_win32_error(kernel32, use_le, ERROR_ACCESS_DENIED)
            return (None, False, err, exe_name)
        rid, uiaccess, err = _read_token_integrity_and_uiaccess(
            htok.value,
            kernel32=kernel32,
            advapi32=advapi32,
            use_ctypes_last_error=use_le,
        )
        return (rid, uiaccess, err, exe_name)
    finally:
        if htok.value:
            kernel32.CloseHandle(htok.value)
        if close_proc and hproc:
            kernel32.CloseHandle(hproc)


def is_windows_admin_or_high_integrity() -> bool:
    """Return True when running on Windows at High/System integrity (or with UIAccess=1)."""
    if sys.platform != "win32":
        return False
    rid, uiaccess, _, _ = get_process_integrity_info(None)
    if uiaccess:
        return True
    return rid is not None and rid >= SECURITY_MANDATORY_HIGH_RID


def relaunch_windows_as_admin(executable: str | None = None, args: list[str] | None = None) -> bool:
    """Prompt Windows UAC (`ShellExecuteW(..., 'runas', ...)`) to relaunch MiniSkydive elevated."""
    if sys.platform != "win32":
        return False
    _, _, _, shell32, _ = _get_uipi_dlls()
    if shell32 is None or not hasattr(shell32, "ShellExecuteW"):
        return False
    exe = executable or sys.executable
    arg_list = list(sys.argv) if args is None else list(args)
    params = subprocess.list2cmdline(arg_list) if arg_list else ""
    rc = int(shell32.ShellExecuteW(None, "runas", exe, params, None, 1) or 0)
    return rc > 32


def check_windows_uipi_target(px: int | None = None, py: int | None = None) -> tuple[bool, str]:
    """Check whether Windows UIPI would silently block `SendInput` to the target child/root window.

    Checks both the hit child window (`WindowFromPoint`) and its top-level root window (`GetAncestor(..., GA_ROOT)`),
    or the active foreground window for pure keyboard input when `(px, py)` is omitted.
    """
    if sys.platform != "win32":
        return (True, "")
    _, _, user32, _, _ = _get_uipi_dlls()
    if user32 is None or not hasattr(user32, "GetWindowThreadProcessId"):
        return (True, "")

    self_rid, self_uiaccess, _, _ = get_process_integrity_info(None)
    if self_uiaccess or self_rid is None or self_rid >= SECURITY_MANDATORY_HIGH_RID:
        return (True, "")

    hwnds: list[int] = []
    if px is not None and py is not None and hasattr(user32, "WindowFromPoint"):
        h_hit = int(user32.WindowFromPoint(_POINT(int(px), int(py))) or 0)
        if h_hit:
            hwnds.append(h_hit)
    elif hasattr(user32, "GetForegroundWindow"):
        h_fg = int(user32.GetForegroundWindow() or 0)
        if h_fg:
            hwnds.append(h_fg)

    if hwnds and hasattr(user32, "GetAncestor"):
        h_root = int(user32.GetAncestor(hwnds[0], GA_ROOT) or 0)
        if h_root and h_root not in hwnds:
            hwnds.append(h_root)

    my_pid = os.getpid()
    seen_pids: set[int] = set()
    for hwnd in hwnds:
        pid_val = ctypes.c_uint32(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
        pid = int(pid_val.value)
        if not pid or pid == my_pid or pid in seen_pids:
            continue
        seen_pids.add(pid)
        t_rid, _, err, exe_name = get_process_integrity_info(pid)
        blocked = (err == ERROR_ACCESS_DENIED) or (t_rid is not None and t_rid > self_rid)
        if blocked:
            title = ""
            if hasattr(user32, "GetWindowTextW"):
                tbuf = ctypes.create_unicode_buffer(128)
                if user32.GetWindowTextW(hwnd, tbuf, 128) > 0:
                    title = tbuf.value.strip()
            target_desc = exe_name or title or f"pid={pid}"
            if exe_name and title and exe_name.lower() not in title.lower():
                target_desc = f"{exe_name} ({title})"
            t_lbl = "High/Admin (access denied)" if err == ERROR_ACCESS_DENIED and t_rid is None else _integrity_label(t_rid)
            return (
                False,
                f"Windows UIPI blocked: target window '{target_desc}' runs at {t_lbl}, "
                f"higher than MiniSkydive ({_integrity_label(self_rid)}, UIAccess=0). "
                "Please take over this step manually or click 'Restart as Admin' in Settings.",
            )
    return (True, "")


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", ctypes.c_uint32 * 3),
    ]


_DPI_INITIALIZED = False


def enable_windows_dpi_awareness() -> None:
    """Enable Per-Monitor DPI Awareness v2 on Windows so physical pixels == SendInput coordinates."""
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED or sys.platform != "win32":
        return
    _DPI_INITIALIZED = True
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4 & ((1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1))):
                return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # type: ignore[attr-defined]
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
    except Exception:
        pass


def get_windows_primary_bounds() -> tuple[int, int, int, int]:
    """Return `(0, 0, width, height)` of the primary Windows display in physical pixels."""
    if sys.platform != "win32":
        sim = os.environ.get("MINISKYDIVE_PRIMARY_BOUNDS", "").strip().lower()
        if "x" in sim:
            try:
                sw, sh = (int(p) for p in sim.split("x", 1))
                if sw > 0 and sh > 0:
                    return (0, 0, sw, sh)
            except Exception:
                pass
        return (0, 0, 1920, 1080)
    enable_windows_dpi_awareness()
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    w = max(1, int(user32.GetSystemMetrics(SM_CXSCREEN)))
    h = max(1, int(user32.GetSystemMetrics(SM_CYSCREEN)))
    return (0, 0, w, h)


def get_windows_virtual_bounds() -> tuple[int, int, int, int]:
    """Return `(vx, vy, vw, vh)` across the entire Windows virtual desktop."""
    if sys.platform != "win32":
        return (0, 0, 1920, 1080)
    enable_windows_dpi_awareness()
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    vw = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    if vw <= 0 or vh <= 0:
        return get_windows_primary_bounds()
    return (vx, vy, vw, vh)


def check_windows_permissions() -> dict[str, Any]:
    """Report Windows Win32 availability and primary screen dimensions."""
    info: dict[str, Any] = {
        "platform": sys.platform,
        "win32_available": sys.platform == "win32",
        "screen_recording": False,
        "accessibility": False,
        "logical_width": None,
        "logical_height": None,
    }
    if sys.platform != "win32":
        return info
    try:
        _, _, w, h = get_windows_primary_bounds()
        info["screen_recording"] = True
        info["accessibility"] = True
        info["logical_width"] = float(w)
        info["logical_height"] = float(h)
    except Exception as exc:
        info["win32_error"] = str(exc)
    return info


def recent_synthetic_esc(window_s: float = 0.20) -> bool:
    return (time.monotonic() - _LAST_SYNTHETIC_ESC_AT) <= window_s


def list_windows_monitors() -> list[tuple[int, int, int, int]]:
    """Return 0-based monitor rects `(left, top, width, height)` in physical pixels (primary first)."""
    if sys.platform != "win32":
        return [get_windows_primary_bounds()]
    try:
        import mss

        mss_factory = getattr(mss, "MSS", mss.mss)
        with mss_factory() as sct:
            mons = list(sct.monitors[1:]) if len(sct.monitors) > 1 else [sct.monitors[0]]
        return [(int(m["left"]), int(m["top"]), int(m["width"]), int(m["height"])) for m in mons]
    except Exception:
        return [get_windows_primary_bounds()]


def get_foreground_window_rect() -> tuple[int, int, int, int] | None:
    """Physical-pixel `(left, top, width, height)` of the foreground window (DWM frame when available)."""
    if sys.platform != "win32":
        return None
    try:
        enable_windows_dpi_awareness()
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = user32.GetForegroundWindow()
        if not hwnd or user32.IsIconic(hwnd):
            return None
        rect = wintypes.RECT()
        ok = False
        try:
            dwmapi = ctypes.windll.dwmapi  # type: ignore[attr-defined]
            # DWMWA_EXTENDED_FRAME_BOUNDS = 9
            ok = dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(rect), ctypes.sizeof(rect)) == 0
        except Exception:
            ok = False
        if not ok or (rect.right - rect.left) < 80 or (rect.bottom - rect.top) < 80:
            rect = wintypes.RECT()
            ok = bool(user32.GetWindowRect(hwnd, ctypes.byref(rect)))
        if not ok:
            return None
        w = int(rect.right - rect.left)
        h = int(rect.bottom - rect.top)
        if w < 80 or h < 80:
            return None
        if int(rect.left) <= 0 and int(rect.top) <= 0 and w >= int(user32.GetSystemMetrics(78)) and h >= int(user32.GetSystemMetrics(79)):
            return None  # desktop shell / maximized full-screen fallback to primary monitor
        return (int(rect.left), int(rect.top), w, h)
    except Exception:
        return None


def capture_windows_screen(
    *,
    max_edge: int = 1280,
    jpeg_quality: int = 65,
    seq: int = 0,
    capture_mode: str = "primary",
    capture_display: int = 0,
) -> ScreenFrame:
    """Capture a Windows screen region (primary/display/active window) via `mss` or GDI fallback."""
    if sys.platform != "win32" and os.environ.get("MINISKYDIVE_ALLOW_MSS_SIM") != "1":
        raise RuntimeError("capture_windows_screen is only available on Windows")
    enable_windows_dpi_awareness()
    mode = (capture_mode or "primary").strip().lower()
    bounds: tuple[int, int, int, int] | None = None
    if mode == "active_window":
        bounds = get_foreground_window_rect()
    elif mode == "display":
        mons = list_windows_monitors()
        if mons:
            bounds = mons[max(0, min(len(mons) - 1, int(capture_display)))]

    rgb: Image.Image | None = None
    try:
        import mss  # type: ignore[import-not-found]

        mss_factory = getattr(mss, "MSS", mss.mss)
        with mss_factory() as sct:
            if bounds is not None:
                bx, by, bw, bh = bounds
                mon = {"left": bx, "top": by, "width": bw, "height": bh}
            else:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                bounds = (int(mon["left"]), int(mon["top"]), int(mon["width"]), int(mon["height"]))
            raw = sct.grab(mon)
            rgb = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    except Exception:
        rgb = None

    if rgb is None:
        _, _, w, h = get_windows_primary_bounds()
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]
        hdc_screen = user32.GetDC(0)
        if not hdc_screen:
            raise RuntimeError("Win32 GetDC(0) failed (desktop may be locked / UAC secure desktop active)")
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # negative = top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        bits_ptr = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(
            hdc_mem,
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
            ctypes.byref(bits_ptr),
            None,
            0,
        )
        if not hbmp or not bits_ptr.value:
            if hdc_mem:
                gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_screen)
            raise RuntimeError("Win32 CreateDIBSection failed")
        old_obj = gdi32.SelectObject(hdc_mem, hbmp)
        try:
            ok = gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, 0, 0, SRCCOPY | CAPTUREBLT)
            if not ok:
                raise RuntimeError("Win32 BitBlt failed")
            buf_bytes = ctypes.string_at(bits_ptr.value, w * h * 4)
            rgb = Image.frombuffer("RGBA", (w, h), buf_bytes, "raw", "BGRA", 0, 1).convert("RGB")
        finally:
            gdi32.SelectObject(hdc_mem, old_obj)
            gdi32.DeleteObject(hbmp)
            gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_screen)

    pw, ph = rgb.size
    longest = max(pw, ph)
    if max_edge > 0 and longest > max_edge:
        scale = max_edge / float(longest)
        out_w = max(2, int(round(pw * scale)))
        out_h = max(2, int(round(ph * scale)))
        rgb = rgb.resize((out_w, out_h), Image.Resampling.BILINEAR)
    else:
        out_w, out_h = pw, ph

    out_buf = io.BytesIO()
    rgb.save(out_buf, format="JPEG", quality=max(20, min(95, int(jpeg_quality))), optimize=True)
    return ScreenFrame(jpeg_bytes=out_buf.getvalue(), width=out_w, height=out_h, seq=seq, bounds=bounds)


def map_windows_coords(
    x: int | float,
    y: int | float,
    *,
    frame: ScreenFrame | None,
    primary_bounds: tuple[int, int, int, int],
    coord_space: str = "pixel",
) -> tuple[int, int]:
    """Map model coordinates (`0..frame.width` or `0..1000`) to primary Windows display pixels."""
    ox, oy, pw, ph = primary_bounds
    pw, ph = max(1, pw), max(1, ph)
    if coord_space == "pixel" and frame is not None and frame.width > 0 and frame.height > 0:
        # The wire protocol maps 1000 to the last pixel, not the frame extent.
        # Use the same inclusive interval on both sides so 1:1 maps are exact.
        nx = max(0.0, min(1.0, float(x) / max(1, frame.width - 1)))
        ny = max(0.0, min(1.0, float(y) / max(1, frame.height - 1)))
    elif coord_space == "pixel":
        return (
            ox + max(0, min(pw - 1, int(round(float(x))))),
            oy + max(0, min(ph - 1, int(round(float(y))))),
        )
    else:
        nx = max(0.0, min(1.0, float(x) / 1000.0))
        ny = max(0.0, min(1.0, float(y) / 1000.0))
    return (
        ox + max(0, min(pw - 1, int(round(nx * (pw - 1))))),
        oy + max(0, min(ph - 1, int(round(ny * (ph - 1))))),
    )


def normalize_to_win32_absolute(
    px: int,
    py: int,
    virtual_bounds: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Convert virtual-desktop pixel `(px, py)` into `0..65535` `MOUSEEVENTF_VIRTUALDESK` coordinates."""
    vx, vy, vw, vh = virtual_bounds
    vw, vh = max(2, vw), max(2, vh)
    ax = int(round(((px - vx) * 65535.0) / float(vw - 1)))
    ay = int(round(((py - vy) * 65535.0) / float(vh - 1)))
    return (max(0, min(65535, ax)), max(0, min(65535, ay)))


def scroll_pixels_to_ticks(delta_pixels: int) -> int:
    """Convert a protocol pixel scroll delta into Windows wheel notches (1..20).

    Mirrors the Linux executor's pixel->tick mapping (`agent/prompts.py` defines `scroll X Y DX DY`
    in pixels). Small deltas (<= 20) are treated as one notch per unit; larger pixel deltas are
    converted at ~60 px per notch and capped at 20 notches per event.
    """
    n = abs(int(delta_pixels))
    if n == 0:
        return 0
    return max(1, min(20, n if n <= 20 else max(1, n // 60)))


def resolve_windows_vk(key_name: str, *, in_combo: bool = False) -> int | None:
    """Resolve a key name into a Win32 Virtual-Key code (`VK_*`)."""
    k = key_name.strip().lower()
    if not k:
        return None
    # On Windows, models often emit `cmd+c`/`cmd+v`/`cmd+a` out of habit; map `cmd`/`command` in combos
    # to `VK_CONTROL` unless it is a Windows-shell shortcut (`cmd+d`, `cmd+e`), while standalone `cmd` opens Start.
    if k in ("cmd", "command"):
        return 0x11 if in_combo else 0x5B
    if k in WINDOWS_VK:
        return WINDOWS_VK[k]
    if len(k) == 1 and "a" <= k <= "z":
        return ord(k.upper())
    if len(k) == 1 and "0" <= k <= "9":
        return ord(k)
    return None


def _find_windows_shortcut(name: str) -> str | None:
    """Search Windows Start Menu `.lnk` entries and common Program Files directories."""
    target_low = name.strip().lower()
    if not target_low:
        return None
    roots = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("USERPROFILE", "")) / "Desktop",
    ]
    best_partial: str | None = None
    for root in roots:
        if not str(root) or not root.is_dir():
            continue
        try:
            for lnk in root.rglob("*.lnk"):
                stem = lnk.stem.lower()
                if stem == target_low:
                    return str(lnk)
                if best_partial is None and target_low in stem:
                    best_partial = str(lnk)
        except OSError:
            continue
    return best_partial


def _resolve_windows_app_target(raw_name: str, mapped: str) -> str | None:
    """Resolve a Windows application name to a launchable exe/shortcut in milliseconds.

    Handles modern WeChat 4.0 (`Weixin.exe` / `微信.lnk`), legacy `WeChat.exe`, WPS, QQ, etc.
    """
    key_candidates = [mapped.strip().lower(), raw_name.strip().lower()]
    names: list[str] = []
    rel_paths: list[str] = []
    for k in key_candidates:
        if k in _WINDOWS_APP_CANDIDATES:
            c_names, c_rels = _WINDOWS_APP_CANDIDATES[k]
            for n in c_names:
                if n not in names:
                    names.append(n)
            for rp in c_rels:
                if rp not in rel_paths:
                    rel_paths.append(rp)
    for base in (mapped, raw_name):
        b = base.strip()
        if b and b not in names:
            names.append(b)

    # 1. Fast PATH lookup
    for n in names:
        hit = shutil.which(n)
        if hit:
            return hit
        if not n.lower().endswith(".exe"):
            hit2 = shutil.which(n + ".exe")
            if hit2:
                return hit2

    # 2. Fast known install paths across Program Files / LocalAppData / D: drive
    if rel_paths:
        install_roots = [
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
            r"D:\Program Files",
            r"D:\Program Files (x86)",
        ]
        seen_roots: set[str] = set()
        for root in install_roots:
            if not root:
                continue
            rk = root.lower()
            if rk in seen_roots:
                continue
            seen_roots.add(rk)
            for rp in rel_paths:
                cand = Path(root) / rp
                if cand.is_file():
                    return str(cand)

    # 3. Windows App Paths registry (fast O(1) lookup, no shell spawn)
    if sys.platform == "win32":
        try:
            import winreg  # type: ignore[import-not-found]

            for n in names:
                exe_name = n if n.lower().endswith(".exe") else f"{n}.exe"
                for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                    try:
                        with winreg.OpenKey(
                            hive,
                            rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}",
                        ) as k:
                            val, _ = winreg.QueryValueEx(k, None)
                            if isinstance(val, str):
                                cleaned_val = val.strip().strip('"')
                                if cleaned_val and Path(cleaned_val).is_file():
                                    return cleaned_val
                    except OSError:
                        continue
        except Exception:
            pass

    # 4. Start Menu & Desktop `.lnk` search across all candidate aliases (e.g. "WeChat" -> "微信.lnk")
    for n in names:
        stem = n[:-4] if n.lower().endswith(".exe") else n
        sc = _find_windows_shortcut(stem)
        if sc:
            return sc
    return None


def should_use_clipboard_paste(text: str) -> bool:
    """Route CJK/non-ASCII, multiline, or >12-char text via Win32 CF_UNICODETEXT clipboard paste;
    keep short pure-ASCII inputs (e.g. Calculator `240-65`) on direct SendInput."""
    if not text:
        return False
    return len(text) > 12 or "\n" in text or "\r" in text or any(ord(ch) >= 128 for ch in text)


def _open_win32_clipboard(retries: int = 5) -> bool:
    if sys.platform != "win32":
        return False
    try:
        windll = getattr(ctypes, "windll", None)
        u32 = getattr(windll, "user32", None)
        k32 = getattr(windll, "kernel32", None)
        if (
            u32 is None
            or k32 is None
            or not callable(getattr(u32, "OpenClipboard", None))
            or not callable(getattr(u32, "SetClipboardData", None))
            or not callable(getattr(k32, "GlobalAlloc", None))
        ):
            return False
        u32.OpenClipboard.argtypes = [ctypes.c_void_p]
        u32.OpenClipboard.restype = ctypes.c_int
        for _ in range(max(1, retries)):
            if u32.OpenClipboard(None):
                return True
            time.sleep(0.01)
    except Exception:
        return False
    return False


def _read_win32_clipboard_text() -> str | None:
    if not _open_win32_clipboard():
        return None
    u32 = ctypes.windll.user32  # type: ignore[attr-defined]
    k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    try:
        u32.GetClipboardData.argtypes = [ctypes.c_uint]
        u32.GetClipboardData.restype = ctypes.c_void_p
        u32.CloseClipboard.argtypes = []
        u32.CloseClipboard.restype = ctypes.c_int
        k32.GlobalLock.argtypes = [ctypes.c_void_p]
        k32.GlobalLock.restype = ctypes.c_void_p
        k32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        k32.GlobalUnlock.restype = ctypes.c_int
        handle = u32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = k32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            k32.GlobalUnlock(handle)
    except Exception:
        return None
    finally:
        try:
            u32.CloseClipboard()
        except Exception:
            pass


def _write_win32_clipboard_text(text: str) -> bool:
    if not _open_win32_clipboard():
        return False
    u32 = ctypes.windll.user32  # type: ignore[attr-defined]
    k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    hmem = None
    try:
        u32.EmptyClipboard.argtypes = []
        u32.EmptyClipboard.restype = ctypes.c_int
        u32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        u32.SetClipboardData.restype = ctypes.c_void_p
        u32.CloseClipboard.argtypes = []
        u32.CloseClipboard.restype = ctypes.c_int
        k32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
        k32.GlobalAlloc.restype = ctypes.c_void_p
        k32.GlobalLock.argtypes = [ctypes.c_void_p]
        k32.GlobalLock.restype = ctypes.c_void_p
        k32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        k32.GlobalUnlock.restype = ctypes.c_int
        k32.GlobalFree.argtypes = [ctypes.c_void_p]
        k32.GlobalFree.restype = ctypes.c_void_p
        if not u32.EmptyClipboard():
            return False
        raw_utf16 = text.encode("utf-16-le") + b"\x00\x00"
        hmem = k32.GlobalAlloc(GMEM_MOVEABLE, len(raw_utf16))
        if not hmem:
            return False
        ptr = k32.GlobalLock(hmem)
        if not ptr:
            k32.GlobalFree(hmem)
            hmem = None
            return False
        try:
            ctypes.memmove(ptr, raw_utf16, len(raw_utf16))
        finally:
            k32.GlobalUnlock(hmem)
        if not u32.SetClipboardData(CF_UNICODETEXT, hmem):
            k32.GlobalFree(hmem)
            hmem = None
            return False
        # Ownership transfers to Windows clipboard on success
        hmem = None
        return True
    except Exception:
        if hmem:
            try:
                k32.GlobalFree(hmem)
            except Exception:
                pass
        return False
    finally:
        try:
            u32.CloseClipboard()
        except Exception:
            pass


class WindowsExecutor:
    """Real Windows 10/11 desktop executor via Win32 `SendInput`."""

    def __init__(
        self,
        *,
        app_open_wait_ms: int = 200,
        coord_space: str = "pixel",
        rust_authority_only: bool = True,
        rust_bridge: Any = None,
    ) -> None:
        if not rust_authority_only:
            raise ValueError(
                "rust_authority_only=False is disabled by Gate 1 Stage B: "
                "Python direct SendInput is prohibited; route all desktop input via Rust Safety Gate (rust_bridge)."
            )
        self.app_open_wait_ms = app_open_wait_ms
        self.coord_space = coord_space
        self._rust_authority_only = True
        self.rust_bridge = rust_bridge
        self.authority_connected = rust_bridge is not None

    @property
    def rust_authority_only(self) -> bool:
        return True

    @rust_authority_only.setter
    def rust_authority_only(self, value: bool) -> None:
        if not value:
            raise ValueError(
                "rust_authority_only cannot be disabled at runtime (Gate 1 Stage B): "
                "Rust Safety Gate is the sole Windows desktop input authority."
            )

    def _send_inputs(self, items: list[_INPUT]) -> None:
        raise RuntimeError(
            "Direct Python SendInput disabled (Gate 1 Stage B): "
            "route all Windows desktop input through Rust Safety Gate (rust_bridge)."
        )

    def _mouse_input(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> _INPUT:
        inp = _INPUT()
        inp.type = INPUT_MOUSE
        inp.u.mi = _MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=ctypes.c_uint32(data & 0xFFFFFFFF).value,
            dwFlags=flags,
            time=0,
            dwExtraInfo=SYNTHETIC_WIN_TAG,
        )
        return inp

    def _vk_input(self, vk: int, *, up: bool = False) -> _INPUT:
        global _LAST_SYNTHETIC_ESC_AT
        if vk == 0x1B:
            _LAST_SYNTHETIC_ESC_AT = time.monotonic()
        flags = KEYEVENTF_KEYUP if up else 0
        if vk in EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        scan = 0
        if sys.platform == "win32":
            try:
                scan = int(ctypes.windll.user32.MapVirtualKeyW(vk, 0)) & 0xFFFF  # type: ignore[attr-defined]
            except Exception:
                scan = 0
        inp = _INPUT()
        inp.type = INPUT_KEYBOARD
        inp.u.ki = _KEYBDINPUT(
            wVk=vk,
            wScan=scan,
            dwFlags=flags,
            time=0,
            dwExtraInfo=SYNTHETIC_WIN_TAG,
        )
        return inp

    def _unicode_inputs(self, text: str) -> list[_INPUT]:
        """Encode arbitrary Unicode (including CJK & surrogate-pair emoji) into `KEYEVENTF_UNICODE` events."""
        events: list[_INPUT] = []
        for ch in text:
            if ch == "\r":
                continue
            if ch == "\n":
                events.append(self._vk_input(0x0D, up=False))
                events.append(self._vk_input(0x0D, up=True))
                continue
            if ch == "\t":
                events.append(self._vk_input(0x09, up=False))
                events.append(self._vk_input(0x09, up=True))
                continue
            utf16 = ch.encode("utf-16-le")
            for i in range(0, len(utf16), 2):
                unit = int.from_bytes(utf16[i : i + 2], "little")
                down = _INPUT()
                down.type = INPUT_KEYBOARD
                down.u.ki = _KEYBDINPUT(wVk=0, wScan=unit, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=SYNTHETIC_WIN_TAG)
                up = _INPUT()
                up.type = INPUT_KEYBOARD
                up.u.ki = _KEYBDINPUT(
                    wVk=0,
                    wScan=unit,
                    dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                    time=0,
                    dwExtraInfo=SYNTHETIC_WIN_TAG,
                )
                events.extend((down, up))
        return events

    def _paste_text_via_clipboard(self, text: str) -> bool:
        """Circuit-broken in Gate 1 Stage B: Ctrl+V injection must execute via Rust Safety Gate."""
        raise RuntimeError(
            "Direct Python Ctrl+V paste disabled (Gate 1 Stage B): "
            "delegate type/paste via Rust Safety Gate (rust_bridge)."
        )

    def _move_abs(self, px: int, py: int) -> None:
        raise RuntimeError(
            "Direct Python mouse move disabled (Gate 1 Stage B): "
            "route pointer movement through Rust Safety Gate (rust_bridge)."
        )

    def _exec_win32_sync(self, cmd: ActionCommand, frame: ScreenFrame | None) -> None:
        raise RuntimeError(
            "Direct Python Win32 input execution disabled (Gate 1 Stage B/C): "
            "route all desktop actions through Rust Safety Gate (rust_bridge)."
        )

    async def _open_app(self, raw_name: str) -> None:
        cleaned = raw_name.strip().strip('"').strip("'")
        if not cleaned:
            return
        mapped = WINDOWS_APP_ALIASES.get(cleaned.lower(), WINDOWS_APP_ALIASES.get(cleaned, cleaned))
        # Direct URI scheme (e.g. `ms-settings:`)
        if mapped.endswith(":") or "://" in mapped:
            os.startfile(mapped)  # type: ignore[attr-defined]
            if self.app_open_wait_ms > 0:
                await asyncio.sleep(self.app_open_wait_ms / 1000.0)
            return

        target: str | None = _resolve_windows_app_target(cleaned, mapped)

        if target:
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            proc = await asyncio.create_subprocess_exec(
                "cmd.exe",
                "/c",
                "start",
                "",
                mapped,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            rc = await proc.wait()
            if rc != 0:
                raise RuntimeError(f"Failed to open Windows application {raw_name!r}")
        if self.app_open_wait_ms > 0:
            await asyncio.sleep(self.app_open_wait_ms / 1000.0)

    async def _open_url(self, raw_url: str) -> None:
        url = raw_url.strip()
        if not url:
            return
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
            url = "https://" + url
        if hasattr(os, "startfile"):
            os.startfile(url)  # type: ignore[attr-defined]
        else:
            webbrowser.open(url)
        if self.app_open_wait_ms > 0:
            await asyncio.sleep(self.app_open_wait_ms / 1000.0)

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        t0 = time.perf_counter()
        verb = cmd.verb.lower()
        if verb in ("noop", "done", "say", "escalate", "pen", "marker", "label", "caption", "clear"):
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if sys.platform != "win32":
            return ActionResult(
                command=cmd,
                ok=False,
                error="WindowsExecutor only runs on Windows",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                simulated=False,
            )
        try:
            if verb == "wait":
                ms = max(0, min(2_000, int(cmd.args.get("ms", 200))))
                await asyncio.sleep(ms / 1000.0)
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            if verb == "open_app":
                await self._open_app(str(cmd.args.get("text", "")))
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            if verb == "open_url":
                await self._open_url(str(cmd.args.get("text", "")))
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            # YU-PERF-3.1 Gate 1 Stage B: Rust Safety Gate is unconditionally the sole desktop input authority.
            if self.rust_bridge is None or not self.authority_connected:
                return ActionResult(
                    command=cmd,
                    ok=False,
                    error="ExecutionFailed: rust_authority_disconnected (Python direct SendInput disabled; degrade to Guide mode)",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            try:
                return await self.rust_bridge(cmd, frame)
            except Exception as bridge_exc:
                self.authority_connected = False
                return ActionResult(
                    command=cmd,
                    ok=False,
                    error=f"ExecutionFailed: rust_authority_bridge_error: {bridge_exc}",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
        except Exception as exc:
            return ActionResult(
                command=cmd,
                ok=False,
                error=str(exc),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
