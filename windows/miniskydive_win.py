"""鱼control (fork of MiniSkydive) Native Windows 10/11 Floating Companion & Click-Through Ink Overlay.

Zero Electron / zero heavy Qt dependency — runs directly on standard Python (`tkinter` + Win32 `ctypes` + `websockets` + `sounddevice`):
  - Full-screen click-through topmost overlay (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST`)
    for on-screen ink (`pen`, `marker`, `label`, `caption`, `clear`) with automatic smooth expiry
  - Draggable bottom-center dark floating bar (`Listening` / `Working` / `Paused`, Live Mic, Text bar, `Stop`)
  - Full `/v1/session` protocol client: 24 kHz live microphone streaming, change-gated screen streaming,
    on-demand `media.frame.request` (`fresh_frame`), and Win32 `SendInput` command execution
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import ctypes
import io
import json
import os
import queue
import re
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.windows_executor import (
    WindowsExecutor,
    capture_windows_screen,
    enable_windows_dpi_awareness,
    get_windows_primary_bounds,
    is_windows_admin_or_high_integrity,
    relaunch_windows_as_admin,
)
from skydive_agent.api.skydive_session import resample_pcm16
from skydive_agent.audio.echo_filter import SelfAudioGate
from skydive_agent.types import ScreenFrame

MEDIA_HEADER = struct.Struct(">BdI")
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_NON_VISIBLE_ASCII_RE = re.compile(r"[^\x21-\x7e]+")


class _WindowsTtsSpeaker:
    """Speak short assistant replies via Windows SAPI (System.Speech) without blocking Tk."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self.busy = threading.Event()

    def speak(self, text: str) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        self.stop()
        if sys.platform != "win32":
            return
        script = (
            "Add-Type -AssemblyName System.Speech\n"
            "$b64=$env:YUCONTROL_TTS_B64\n"
            "$text=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b64))\n"
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
            "$s.Rate=1\n"
            "$s.Speak($text)\n"
            "$s.Dispose()\n"
        )
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        env = dict(os.environ)
        env["YUCONTROL_TTS_B64"] = base64.b64encode(clean.encode("utf-8")).decode("ascii")
        self.busy.set()
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            self.busy.clear()
            return
        with self._lock:
            self._proc = proc
        threading.Thread(target=self._wait, args=(proc,), daemon=True).start()

    def _wait(self, proc: subprocess.Popen) -> None:
        try:
            proc.wait()
        except Exception:
            pass
        with self._lock:
            if self._proc is proc:
                self._proc = None
                self.busy.clear()

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self.busy.clear()
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass


def _clean_ascii_field(raw: str) -> str:
    s = _UNICODE_DASH_RE.sub("-", raw or "").replace("：", ":").replace("／", "/").strip()
    return _NON_VISIBLE_ASCII_RE.sub("", s)


def _detect_dpi_scale(root: Any) -> float:
    """Detect active Windows monitor DPI scale factor (e.g. 1.0, 1.25, 1.5, 1.75, 2.0)."""
    try:
        fpix = getattr(root, "winfo_fpixels", None)
        if callable(fpix):
            dpi = float(fpix("1i"))
            if dpi > 40.0:
                return max(1.0, min(3.0, dpi / 96.0))
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            get_dpi = getattr(ctypes.windll.user32, "GetDpiForSystem", None)  # type: ignore[attr-defined]
            if callable(get_dpi):
                dpi = float(get_dpi())
                if dpi > 40.0:
                    return max(1.0, min(3.0, dpi / 96.0))
        except Exception:
            pass
    return 1.0


def _ensure_loopback_no_proxy() -> None:
    for key in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(key, "")
        items = [x.strip() for x in cur.split(",") if x.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in items:
                items.append(host)
                changed = True
        if changed:
            os.environ[key] = ",".join(items)


def _win_settings_path() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "MiniSkydive"
    else:
        base = Path.home() / ".config" / "miniskydive"
    return base / "settings.json"


_SENSITIVE_SETTING_KEYS = ("token", "asr_api_key")


def _dpapi_transform(data: bytes, *, protect: bool) -> bytes | None:
    """Protect/unprotect bytes with Windows DPAPI (current user); None off-Windows or on failure."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class _DataBlob(ctypes.Structure):
            _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.c_void_p)]

        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        buf = ctypes.create_string_buffer(data, len(data))
        in_blob = _DataBlob(len(data), ctypes.cast(buf, ctypes.c_void_p))
        out_blob = _DataBlob()
        fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
        ok = fn(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob))
        if not ok:
            return None
        try:
            return ctypes.string_at(out_blob.pbData, out_blob.cbData) if out_blob.pbData else b""
        finally:
            kernel32.LocalFree(ctypes.c_void_p(out_blob.pbData))
    except Exception:
        return None


def _protect_setting_value(value: Any) -> Any:
    if not isinstance(value, str) or not value or value.startswith("dpapi:"):
        return value
    enc = _dpapi_transform(value.encode("utf-8"), protect=True)
    if enc is None:
        return value
    import base64

    return "dpapi:" + base64.b64encode(enc).decode("ascii")


def _unprotect_setting_value(value: Any) -> Any:
    if not isinstance(value, str) or not value.startswith("dpapi:"):
        return value
    import base64

    try:
        raw = _dpapi_transform(base64.b64decode(value[6:]), protect=False)
    except Exception:
        return value
    return raw.decode("utf-8") if raw is not None else value


def _load_saved_win_settings() -> dict[str, Any]:
    p = _win_settings_path()
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key in _SENSITIVE_SETTING_KEYS:
                    if key in data:
                        data[key] = _unprotect_setting_value(data[key])
                return data
    except Exception:
        pass
    return {}


def _save_win_settings(data: dict[str, Any]) -> None:
    p = _win_settings_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        existing = _load_saved_win_settings()
        existing.update({k: v for k, v in data.items() if v is not None})
        for key in _SENSITIVE_SETTING_KEYS:
            if key in existing:
                existing[key] = _protect_setting_value(existing[key])
        p.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[WIN-SETTINGS] Persist warning: {exc}", flush=True)


def _compute_masked_screen_diff(prev_gray: np.ndarray | None, gray: np.ndarray) -> float:
    """Compute screen-change ratio while masking out the bottom taskbar & floating bar zone."""
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 1.0
    h, w = gray.shape
    mask = np.ones((h, w), dtype=bool)
    # Mask bottom taskbar, the old bottom zone (compat), and the new top-center bar strip
    taskbar_y = max(1, int(h * 0.92))
    bar_y = max(1, int(h * 0.76))
    bar_x0 = int(w * 0.20)
    bar_x1 = int(w * 0.80)
    mask[taskbar_y:, :] = False
    mask[bar_y:, bar_x0:bar_x1] = False
    top_strip = max(1, int(h * 0.10))
    top_x0 = int(w * 0.18)
    top_x1 = int(w * 0.82)
    mask[:top_strip, top_x0:top_x1] = False
    changed = (np.abs(gray - prev_gray) >= 14) & mask
    valid = int(np.sum(mask))
    return float(np.sum(changed)) / float(max(1, valid))

INK_PALETTE: dict[str, str] = {
    "coral": "#FF685C",
    "amber": "#FFB547",
    "gold": "#F5C451",
    "sky": "#38BDF8",
    "cyan": "#22D3EE",
    "mint": "#34D399",
    "emerald": "#10B981",
    "green": "#22C55E",
    "rose": "#F472B6",
    "pink": "#EC4899",
    "red": "#EF4444",
    "violet": "#A78BFA",
    "purple": "#9333EA",
    "blue": "#3B82F6",
    "orange": "#FB923C",
    "yellow": "#FACC15",
    "white": "#F8FAFC",
    "ink": "#162235",
    "black": "#111827",
    "gray": "#94A3B8",
    "grey": "#94A3B8",
    "brown": "#92400E",
}

TRANSPARENT_KEY = "#010203"


def _resolve_hex_color(name: str | None, default: str = "#FF685C") -> str:
    if not name:
        return default
    s = name.strip()
    if s.startswith("#") and len(s) == 7:
        return s
    return INK_PALETTE.get(s.lower(), default)


def _make_win32_tool_window(hwnd: int) -> None:
    """Remove a top-level window from the taskbar and Alt+Tab."""
    if sys.platform != "win32" or not hwnd:
        return
    GWL_EXSTYLE = -20
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_APPWINDOW = 0x00040000
    SWP_NOSIZE = 0x0001
    SWP_NOMOVE = 0x0002
    SWP_NOZORDER = 0x0004
    SWP_NOACTIVATE = 0x0010
    SWP_FRAMECHANGED = 0x0020
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    try:
        style = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE)) & 0xFFFFFFFF
        new_style = (style | WS_EX_TOOLWINDOW) & ~WS_EX_APPWINDOW
        if new_style != style:
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ctypes.c_long(new_style).value)
            user32.SetWindowPos(
                hwnd,
                0,
                0,
                0,
                0,
                0,
                SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
    except Exception:
        pass


def _hide_tk_window_from_taskbar(win: Any) -> None:
    """Apply tool-window exstyle to a Tk top-level, including after Tk maps it."""
    if sys.platform != "win32":
        return

    def apply() -> None:
        try:
            win.update_idletasks()
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            hwnd = int(user32.GetParent(int(win.winfo_id())) or int(win.winfo_id()))
            _make_win32_tool_window(hwnd)
        except Exception:
            pass

    apply()
    try:
        win.after(150, apply)
    except Exception:
        pass


def _make_win32_click_through(hwnd: int) -> None:
    """Apply `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE` + colorkey + capture exclusion."""
    if sys.platform != "win32" or not hwnd:
        return
    GWL_EXSTYLE = -20
    WS_EX_LAYERED = 0x00080000
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_APPWINDOW = 0x00040000
    WS_EX_NOACTIVATE = 0x08000000
    LWA_COLORKEY = 0x00000001
    WDA_EXCLUDEFROMCAPTURE = 0x00000011
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    style = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE)) & 0xFFFFFFFF
    new_style = (style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE) & ~WS_EX_APPWINDOW
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ctypes.c_long(new_style).value)
    # Reinforce BGR colorkey for TRANSPARENT_KEY="#010203" -> 0x00030201
    if hasattr(user32, "SetLayeredWindowAttributes"):
        try:
            user32.SetLayeredWindowAttributes(hwnd, 0x00030201, 255, LWA_COLORKEY)
        except Exception:
            pass
    # Exclude HUD ink & Virtual AI Cursor from screen capture on Win10 2004+ / Win11 so VLM never sees its own cursor badge
    if hasattr(user32, "SetWindowDisplayAffinity"):
        try:
            user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:
            pass


UI_BG = "#0B1018"
UI_PANEL = "#101A2B"
UI_PANEL_ALT = "#131E30"
UI_BORDER = "#314666"
UI_TEXT = "#E6EDF7"
UI_MUTED = "#8FA3BD"
UI_ACCENT = "#38BDF8"
UI_ACCENT_SOFT = "#1E3A5F"
UI_DANGER = "#DC2626"
UI_SUCCESS = "#34D399"


def _make_win32_rounded(hwnd: int) -> None:
    """Ask Windows 11 DWM for rounded corners on the borderless floating bar."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        dwmapi = ctypes.windll.dwmapi  # type: ignore[attr-defined]
        pref = ctypes.c_int(2)  # DWMWCP_ROUND
        dwmapi.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(pref), ctypes.sizeof(pref))
    except Exception:
        pass


def _make_win32_double_buffered(hwnd: int) -> None:
    """Enable WS_EX_COMPOSITED on a Win32 top-level window to prevent flicker."""
    if sys.platform != "win32" or not hwnd:
        return
    GWL_EXSTYLE = -20
    WS_EX_COMPOSITED = 0x02000000
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    try:
        style = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE))
        if not style & WS_EX_COMPOSITED:
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_COMPOSITED)
    except Exception:
        pass


class _XRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_short),
        ("y", ctypes.c_short),
        ("width", ctypes.c_ushort),
        ("height", ctypes.c_ushort),
    ]


def _collect_x11_window_chain(x11: Any, dpy: int, win_id: int) -> list[int]:
    x11.XQueryTree.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
        ctypes.POINTER(ctypes.c_uint),
    ]
    x11.XQueryTree.restype = ctypes.c_int
    x11.XFree.argtypes = [ctypes.c_void_p]
    chain = [int(win_id)]
    cur = int(win_id)
    for _ in range(6):
        root_w = ctypes.c_ulong(0)
        parent_w = ctypes.c_ulong(0)
        children_p = ctypes.POINTER(ctypes.c_ulong)()
        nchildren = ctypes.c_uint(0)
        if not x11.XQueryTree(dpy, cur, ctypes.byref(root_w), ctypes.byref(parent_w), ctypes.byref(children_p), ctypes.byref(nchildren)):
            break
        if children_p:
            x11.XFree(children_p)
        pw = int(parent_w.value)
        rw = int(root_w.value)
        if not pw or pw == rw or pw in chain:
            break
        chain.append(pw)
        cur = pw
    return chain


_X11_ERR_HANDLER_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_NOOP_X11_ERR_HANDLER = _X11_ERR_HANDLER_TYPE(lambda _dpy, _ev: 0)


def _sync_x11_overlay_shape(win_id: int, bboxes: list[tuple[int, int, int, int]]) -> None:
    """On X11 desktop simulations (Xvfb / WSLg), cut out `TRANSPARENT_KEY` and make input click-through via XShape."""
    if sys.platform == "win32" or not win_id:
        return
    try:
        x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
        xext = ctypes.cdll.LoadLibrary("libXext.so.6")
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XFlush.argtypes = [ctypes.c_void_p]
        xext.XShapeCombineRectangles.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_XRectangle),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        x11.XSetErrorHandler.argtypes = [ctypes.c_void_p]
        x11.XSetErrorHandler.restype = ctypes.c_void_p
        x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return
        prev_h = x11.XSetErrorHandler(ctypes.cast(_NOOP_X11_ERR_HANDLER, ctypes.c_void_p))
        try:
            targets = _collect_x11_window_chain(x11, dpy, int(win_id))
            rects: list[_XRectangle] = []
            for x0, y0, x1, y1 in bboxes:
                rx = max(0, int(x0) - 3)
                ry = max(0, int(y0) - 3)
                rw = max(1, int(x1 - x0) + 6)
                rh = max(1, int(y1 - y0) + 6)
                rects.append(_XRectangle(rx, ry, rw, rh))
            arr = (_XRectangle * len(rects))(*rects) if rects else None
            for target_xid in targets:
                # ShapeInput (2) = empty -> 100% click-through on X11 (matches Win32 WS_EX_TRANSPARENT)
                xext.XShapeCombineRectangles(dpy, target_xid, 2, 0, 0, None, 0, 0, 0)
                # ShapeBounding (0) = union of active canvas item bounding boxes
                if arr is not None:
                    xext.XShapeCombineRectangles(dpy, target_xid, 0, 0, 0, arr, len(rects), 0, 0)
                else:
                    xext.XShapeCombineRectangles(dpy, target_xid, 0, 0, 0, None, 0, 0, 0)
            x11.XSync(dpy, 0)
        finally:
            x11.XSetErrorHandler(prev_h)
            x11.XCloseDisplay(dpy)
    except Exception:
        pass


_UI_ZH: dict[str, str] = {
    "Listening": "聆听中", "Working": "执行中", "Paused": "已暂停", "Hearing": "收音中",
    "Action": "执行中", "Planning": "规划中", "Search": "检索中", "Tool": "工具中",
    "Idle": "空闲", "Offline": "离线", "Reconnecting": "重连中", "Interrupted": "已中断",
    "Connecting": "连接中", "Sync": "同步中", "Thinking": "思考中", "Retry": "重试",
    "Mic ON": "麦克风 开", "Mic OFF": "麦克风 关", "Stop": "停止", "Save & Apply": "保存并应用",
    "Close": "关闭", "Task History": "任务历史", "Clear Finished": "清除已完成",
    "Voice replies (TTS)": "语音播报 (TTS)", "Recognition language:": "识别语言：",
    "Speech Recognition (ASR)": "语音识别 (ASR)", "Control Target": "控制目标",
    "Screen Capture Source": "屏幕捕获来源", "Protocol / API Mode": "协议 / API 模式",
    "Primary": "主屏", "Active Window": "当前窗口", "Auto": "自动", "中文": "中文", "English": "英文",
    "Dark": "深色", "Light": "浅色", "Clear Glass": "透明玻璃", "Appearance": "外观",
    "Interface language": "界面语言",
    "鱼control 设置": "鱼control 设置", "Open Web Mirror": "打开网页镜像",
    "Restart as Admin": "以管理员身份重启", "Vision LLM API Key (leave blank to keep existing)": "视觉模型 API Key（留空保持原值）",
    "Vision LLM Base URL / Realtime WS URL": "视觉模型 Base URL / 实时 WS 地址",
    "Vision / Realtime Model ID": "视觉 / 实时模型 ID",
    "Remote ASR API Key (optional)": "远程 ASR API Key（可选）",
    "Remote ASR API Key (if any)": "远程 ASR API Key（如有）",
    "Capture max edge (640-3840)": "捕获最长边 (640-3840)",
    "Capture JPEG quality (30-95)": "捕获 JPEG 质量 (30-95)",
    "Control Target": "控制目标", "Windows Desktop": "Windows 桌面", "Android Phone (ADB)": "Android 手机 (ADB)",
    "Virtual AI Cursor ON": "虚拟 AI 光标 开", "Virtual Cursor OFF": "虚拟光标 关",
    "Local (中文 SenseVoice)": "本地 (中文 SenseVoice)", "Dual (中/英 双引擎)": "双引擎 (中/英)",
    "Remote ASR API": "远程 ASR API", "Voice replies (TTS)": "语音播报 (TTS)", "OFF": "关", "ON (Windows SAPI)": "开 (Windows SAPI)",
    "Monitor": "显示器",
}

THEME_PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0B1018", "panel": "#101A2B", "panel_alt": "#131E30", "border": "#314666",
        "text": "#E6EDF7", "muted": "#8FA3BD", "accent": "#38BDF8", "entry": "#0A111E",
        "success": "#34D399", "danger": "#DC2626", "button": "#1B2638", "button_fg": "#CBD5E1",
    },
    "light": {
        "bg": "#EDF3FB", "panel": "#FCFEFF", "panel_alt": "#EAF2FC", "border": "#C9D8EA",
        "text": "#20334C", "muted": "#536886", "accent": "#0284C7", "entry": "#F4F8FE",
        "success": "#16A34A", "danger": "#DC2626", "button": "#E5EEF9", "button_fg": "#29405C",
    },
    "glass": {
        "bg": "#0A0D12", "panel": "#0E1218", "panel_alt": "#161C24", "border": "#56606D",
        "text": "#FFFFFF", "muted": "#AEB9C8", "accent": "#4C9AFF", "entry": "#080B0F",
        "success": "#2DD47A", "danger": "#DC2626", "button": "#1A222C", "button_fg": "#D7E0EC",
    },
}


def _detect_system_light() -> bool:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
                return int(winreg.QueryValueEx(k, "AppsUseLightTheme")[0]) == 1
        except Exception:
            pass
    return False


def _resolve_theme_pref(pref: str) -> str:
    pr = str(pref or "dark").strip().lower()
    if pr == "auto":
        return "light" if _detect_system_light() else "dark"
    if pr in THEME_PALETTES:
        return pr
    return "dark"


class MiniSkydiveWindowsClient:
    def __init__(
        self,
        ws_url: str,
        *,
        max_edge: int = 1280,
        tk_module: Any = None,
        owns_backend: bool = False,
        virtual_cursor: bool = True,
    ) -> None:
        enable_windows_dpi_awareness()
        if tk_module is None:
            import tkinter as tk_mod

            self.tk = tk_mod
        else:
            self.tk = tk_module
        self.ws_url = ws_url
        self.max_edge = max_edge
        self.jpeg_quality = 58
        self.owns_backend = bool(owns_backend)
        saved_init = _load_saved_win_settings()
        self.virtual_cursor_enabled = bool(saved_init.get("virtual_cursor", virtual_cursor))
        self.tts_enabled = bool(saved_init.get("tts_enabled", False))
        self._tts = _WindowsTtsSpeaker()
        self._echo_gate = SelfAudioGate()
        self.capture_mode = str(saved_init.get("capture_mode", "primary") or "primary")
        try:
            self.capture_display = int(saved_init.get("capture_display", 0) or 0)
        except (TypeError, ValueError):
            self.capture_display = 0
        self.ui_lang = str(saved_init.get("ui_lang") or "en")
        self.theme_pref = str(saved_init.get("theme") or "dark")
        self.task_history: list[dict[str, Any]] = []
        self._task_index: dict[str, int] = {}
        self.session_id: str = ""
        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.out_queue: asyncio.Queue[tuple[str, Any]] | None = None
        self.net_loop: asyncio.AbstractEventLoop | None = None
        self._live_state_event: asyncio.Event | None = None
        self.stop_flag = threading.Event()

        self.live_on = True
        self.task_active = False
        self.status_label = "Connecting"
        self.executor = WindowsExecutor(coord_space="pixel")

        _, _, self.screen_w, self.screen_h = get_windows_primary_bounds()
        self.root = self.tk.Tk()
        self.root.title("鱼control")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=UI_BG)
        self.dpi_scale = _detect_dpi_scale(self.root)

        self._drag_origin = (0, 0)
        self._build_floating_bar()
        self._layout_floating_bar()
        if sys.platform == "win32":
            try:
                bar_hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()  # type: ignore[attr-defined]
                _make_win32_tool_window(int(bar_hwnd))
                _make_win32_double_buffered(int(bar_hwnd))
                _make_win32_rounded(int(bar_hwnd))
                if callable(getattr(self.root, "after", None)):
                    self.root.after(150, lambda h=int(bar_hwnd): _make_win32_tool_window(h))
            except Exception:
                pass
        self._build_overlay_window()
        self._apply_theme()
        self._badge_text = ""
        self._badge_dot = ""
        self._stop_enabled = False

        self._ink_items: list[tuple[list[int], float]] = []
        self._caption_expiry: float = 0.0
        self._caption_ids: list[int] = []
        self._cursor_item_ids: list[int] = []
        self._cursor_pos: tuple[float, float] = (self.screen_w * 0.5, self.screen_h * 0.5)
        self._cursor_target: tuple[float, float] = self._cursor_pos
        self._cursor_verb: str = "move"
        self._cursor_expiry: float = 0.0

    def _tr(self, text: str) -> str:
        if self.ui_lang.lower().startswith("zh"):
            return _UI_ZH.get(text, text)
        return text

    def _apply_theme(self) -> None:
        name = _resolve_theme_pref(self.theme_pref)
        pal = THEME_PALETTES[name]
        try:
            self.root.configure(bg=pal["bg"])
            self.bar_frame.configure(bg=pal["panel"], highlightbackground=pal["border"], highlightcolor=pal["border"])
            if getattr(self, "accent_hairline", None) is not None:
                self.accent_hairline.configure(bg=pal["accent"])
            self.brand_lbl.configure(bg=pal["panel"], fg=pal["accent"])
            self.status_chip.configure(bg=pal["panel_alt"], highlightbackground=pal["border"])
            self.dot_lbl.configure(bg=pal["panel_alt"])
            self.state_lbl.configure(bg=pal["panel_alt"], fg=pal["text"])
            self.entry_wrap.configure(bg=pal["entry"], highlightbackground=pal["border"])
            self.entry_icon.configure(bg=pal["entry"], fg=pal["muted"])
            self.entry.configure(bg=pal["entry"], fg=pal["text"], insertbackground=pal["accent"])
            for btn, fg in ((self.clear_btn, pal["muted"]), (self.settings_btn, pal["button_fg"]),
                            (self.stop_btn, pal["muted"]), (getattr(self, "history_btn", None), pal["button_fg"])):
                if btn is not None:
                    btn.configure(bg=pal["button"], fg=fg)
            self.mic_btn.configure(bg=pal["accent"])
            self._apply_live_state(self.live_on)
            try:
                self.root.attributes("-alpha", 0.92 if name == "glass" else 1.0)
            except Exception:
                pass
            if sys.platform == "win32":
                try:
                    hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
                    _make_win32_tool_window(int(hwnd))
                    dwm = ctypes.windll.dwmapi
                    val = ctypes.c_int(1 if name == "light" else 0)
                    for attr in (20, 19):
                        dwm.DwmSetWindowAttribute(ctypes.c_void_p(int(hwnd)), attr, ctypes.byref(val), ctypes.sizeof(val))
                    corner = ctypes.c_int(2)
                    dwm.DwmSetWindowAttribute(ctypes.c_void_p(int(hwnd)), 33, ctypes.byref(corner), ctypes.sizeof(corner))
                    backdrop = ctypes.c_int(3 if name == "glass" else 2)
                    dwm.DwmSetWindowAttribute(ctypes.c_void_p(int(hwnd)), 38, ctypes.byref(backdrop), ctypes.sizeof(backdrop))
                except Exception:
                    pass
            self._pal = pal
        except Exception:
            pass

    def _refresh_ui_language(self) -> None:
        try:
            self._apply_status_badge(self.status_label)
            self._apply_live_state(self.live_on)
            if self.task_active:
                self._set_stop_enabled(True)
        except Exception:
            pass

    def _record_task(self, d: dict[str, Any]) -> None:
        tid = str(d.get("task_id") or "")
        if not tid:
            return
        key = f"{self.session_id}:{tid}"
        rec = {"task_id": tid, "title": str(d.get("title") or ""), "state": str(d.get("state") or "active"), "notes": []}
        idx = self._task_index.get(key)
        if idx is None:
            self._task_index[key] = len(self.task_history)
            self.task_history.append(rec)
        else:
            self.task_history[idx].update({k: v for k, v in rec.items() if v or k == "state"})

    def _open_history_dialog(self) -> None:
        tk = self.tk
        win = tk.Toplevel(self.root)
        win.title(self._tr("Task History"))
        win.configure(bg="#111622")
        win.attributes("-topmost", True)
        _hide_tk_window_from_taskbar(win)
        tk.Label(win, text=self._tr("Task History"), fg="#F8FAFC", bg="#111622", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w", padx=16, pady=(12, 6))
        body = tk.Frame(win, bg="#111622")
        body.pack(fill="both", expand=True, padx=16)
        rows = self.task_history[-20:]
        if not rows:
            tk.Label(body, text=("暂无任务记录" if self.ui_lang.lower().startswith("zh") else "No tasks yet."), fg="#94A3B8", bg="#111622").pack(anchor="w", pady=6)
        for rec in reversed(rows):
            title = rec.get("title") or "(untitled)"
            state = rec.get("state") or "active"
            tk.Label(body, text=f"• [{state}] {title}", fg="#E2E8F0", bg="#111622", anchor="w", justify="left", wraplength=420).pack(anchor="w", pady=3)
        btns = tk.Frame(win, bg="#111622")
        btns.pack(fill="x", padx=16, pady=12)

        def _clear_done() -> None:
            keep = [r for r in self.task_history if r.get("state") == "active"]
            self.task_history[:] = keep
            self._task_index.clear()
            for i, r in enumerate(keep):
                self._task_index[f"{self.session_id}:{r['task_id']}"] = i
            win.destroy()
            self._open_history_dialog()

        tk.Button(btns, text=self._tr("Clear Finished"), command=_clear_done, bg="#1E293B", fg="#E2E8F0", relief="flat", padx=10, pady=4).pack(side="left")
        tk.Button(btns, text=self._tr("Close"), command=win.destroy, bg="#1E293B", fg="#CBD5E1", relief="flat", padx=10, pady=4).pack(side="right")

    def _sp(self, px: int) -> int:
        return max(1, int(round(px * self.dpi_scale)))

    def _layout_floating_bar(self) -> None:
        self.root.update_idletasks()
        req_w = int(getattr(self.bar_frame, "winfo_reqwidth", lambda: 0)() or 0)
        req_h = int(getattr(self.bar_frame, "winfo_reqheight", lambda: 0)() or 0)
        max_w = max(360, self.screen_w - self._sp(32))
        bar_w = min(max_w, max(self._sp(720), req_w + self._sp(70)))
        bar_h = max(self._sp(58), req_h + self._sp(8))
        bx = max(16, (self.screen_w - bar_w) // 2)
        by = max(self._sp(12), self._sp(18))
        self.root.geometry(f"{bar_w}x{bar_h}+{bx}+{by}")

    def _build_floating_bar(self) -> None:
        tk = self.tk
        sp = self._sp
        bar = tk.Frame(self.root, bg=UI_PANEL, highlightthickness=1, highlightbackground=UI_BORDER, highlightcolor=UI_BORDER)
        bar.pack(fill="both", expand=True)
        bar.bind("<ButtonPress-1>", self._on_drag_start)
        bar.bind("<B1-Motion>", self._on_drag_move)
        self.bar_frame = bar

        # Top accent hairline gives the bar a crisp edge without extra chrome.
        accent = tk.Frame(bar, bg=UI_ACCENT, height=sp(2))
        accent.pack(side="top", fill="x")
        self.accent_hairline = accent
        content_pad = sp(8)

        self.brand_lbl = tk.Label(
            bar,
            text="◆  鱼control",
            fg=UI_ACCENT,
            bg=UI_PANEL,
            font=("Microsoft YaHei UI", 8, "bold"),
        )
        self.brand_lbl.pack(side="left", padx=(sp(12), sp(8)))
        self.brand_lbl.bind("<ButtonPress-1>", self._on_drag_start)
        self.brand_lbl.bind("<B1-Motion>", self._on_drag_move)

        self.status_chip = tk.Frame(bar, bg=UI_PANEL_ALT, highlightthickness=1, highlightbackground="#22324A")
        self.status_chip.pack(side="left", padx=(0, sp(10)), pady=content_pad)
        self.status_chip.bind("<ButtonPress-1>", self._on_drag_start)
        self.status_chip.bind("<B1-Motion>", self._on_drag_move)

        self.dot_lbl = tk.Label(self.status_chip, text="●", fg=UI_SUCCESS, bg=UI_PANEL_ALT, font=("Segoe UI", 10, "bold"))
        self.dot_lbl.pack(side="left", padx=(sp(10), sp(4)), pady=sp(5))
        self.dot_lbl.bind("<ButtonPress-1>", self._on_drag_start)
        self.dot_lbl.bind("<B1-Motion>", self._on_drag_move)

        self.state_lbl = tk.Label(
            self.status_chip,
            text="LISTENING",
            fg=UI_TEXT,
            bg=UI_PANEL_ALT,
            font=("Segoe UI", 8, "bold"),
            width=11,
            anchor="w",
        )
        self.state_lbl.pack(side="left", padx=(0, sp(8)), pady=sp(5))
        self.state_lbl.bind("<ButtonPress-1>", self._on_drag_start)
        self.state_lbl.bind("<B1-Motion>", self._on_drag_move)

        # Pack right-side controls outside-in so left-to-right visual order is:
        #   [◆ status chip] [entry] [■ Stop] [🎙 Mic ON] [⚙] [✕]
        self.clear_btn = tk.Button(
            bar,
            text="✕",
            command=self._quit_app,
            bg=UI_PANEL_ALT,
            fg="#94A3B8",
            activebackground="#3A1D28",
            activeforeground="#FDA4AF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Segoe UI Symbol", 9, "bold"),
            padx=sp(10),
            pady=sp(6),
        )
        self.clear_btn.pack(side="right", padx=(sp(4), sp(12)), pady=content_pad)

        self.settings_btn = tk.Button(
            bar,
            text="⚙",
            command=self._open_settings_dialog,
            bg=UI_PANEL_ALT,
            fg="#CBD5E1",
            activebackground="#23344F",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Segoe UI Symbol", 10),
            padx=sp(10),
            pady=sp(5),
        )
        self.settings_btn.pack(side="right", padx=(sp(4), sp(2)), pady=content_pad)

        self.mic_btn = tk.Button(
            bar,
            text="🎙 Mic ON",
            command=self._toggle_mic,
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=sp(12),
            pady=sp(6),
        )
        self.mic_btn.pack(side="right", padx=(sp(6), sp(2)), pady=content_pad)

        self.stop_btn = tk.Button(
            bar,
            text="■ " + self._tr("Stop"),
            command=self._on_stop_clicked,
            bg="#162235",
            fg="#64748B",
            disabledforeground="#64748B",
            activebackground=UI_DANGER,
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            state="disabled",
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=sp(10),
            pady=sp(6),
        )
        self.stop_btn.pack(side="right", padx=(sp(4), sp(2)), pady=content_pad)

        self.history_btn = tk.Button(
            bar,
            text="🕘",
            command=self._open_history_dialog,
            bg=UI_PANEL_ALT,
            fg="#CBD5E1",
            activebackground="#23344F",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Segoe UI Symbol", 10),
            padx=sp(8),
            pady=sp(5),
        )
        self.history_btn.pack(side="right", padx=(sp(4), sp(2)), pady=content_pad)

        self.entry_wrap = tk.Frame(bar, bg="#0A111E", highlightthickness=1, highlightbackground="#22324A", highlightcolor=UI_ACCENT)
        self.entry_wrap.pack(side="left", fill="x", expand=True, padx=sp(4), pady=content_pad)
        self.entry_icon = tk.Label(
            self.entry_wrap,
            text="›",
            fg="#5B7FA6",
            bg="#0A111E",
            font=("Segoe UI Symbol", 12, "bold"),
        )
        self.entry_icon.pack(side="left", padx=(sp(9), 0), pady=sp(5))
        self.entry = tk.Entry(
            self.entry_wrap,
            width=1,
            bg="#0A111E",
            fg=UI_TEXT,
            insertbackground=UI_ACCENT,
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=("Microsoft YaHei UI", 10),
        )
        self.entry.pack(side="left", fill="both", expand=True, padx=(sp(6), sp(10)), pady=sp(7))
        self.entry.insert(0, "")
        self.entry.bind("<Return>", self._on_submit_text)
        self.entry.bind("<Escape>", lambda _e: self._on_stop_clicked())
        self.entry.bind("<FocusIn>", lambda _e: self._set_entry_focus(True))
        self.entry.bind("<FocusOut>", lambda _e: self._set_entry_focus(False))

    def _set_entry_focus(self, focused: bool) -> None:
        wrap = getattr(self, "entry_wrap", None)
        if wrap is None:
            return
        try:
            wrap.configure(highlightbackground=UI_ACCENT if focused else "#22324A")
        except Exception:
            pass

    def _refresh_overlay_platform_mask(self) -> None:
        ov = getattr(self, "overlay_win", None)
        if ov is None:
            return
        if sys.platform == "win32":
            hwnd = ctypes.windll.user32.GetParent(ov.winfo_id()) or ov.winfo_id()  # type: ignore[attr-defined]
            _make_win32_click_through(hwnd)
        elif ov.winfo_id():
            find_all = getattr(self.canvas, "find_all", None)
            bboxes: list[tuple[int, int, int, int]] = []
            if callable(find_all):
                for cid in find_all():
                    bb = self.canvas.bbox(cid)
                    if bb and len(bb) == 4:
                        bboxes.append((int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])))
            _sync_x11_overlay_shape(int(ov.winfo_id()), bboxes)

    def _build_overlay_window(self) -> None:
        tk = self.tk
        ov = tk.Toplevel(self.root)
        ov.overrideredirect(True)
        ov.attributes("-topmost", True)
        ov.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        ov.configure(bg=TRANSPARENT_KEY)
        if sys.platform == "win32":
            ov.wm_attributes("-transparentcolor", TRANSPARENT_KEY)
        self.canvas = tk.Canvas(ov, width=self.screen_w, height=self.screen_h, bg=TRANSPARENT_KEY, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        ov.update_idletasks()
        self.overlay_win = ov
        self._refresh_overlay_platform_mask()
        if callable(getattr(self.root, "after", None)):
            self.root.after(80, self._refresh_overlay_platform_mask)

    def _on_drag_start(self, event: Any) -> None:
        self._drag_origin = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag_move(self, event: Any) -> None:
        nx = event.x_root - self._drag_origin[0]
        ny = event.y_root - self._drag_origin[1]
        self.root.geometry(f"+{nx}+{ny}")

    def _post_net(self, kind: str, payload: Any) -> bool:
        loop, out_queue = self.net_loop, self.out_queue
        if loop is None or out_queue is None or loop.is_closed():
            return False
        try:
            # Bind to this connection's queue, never to a future connection.
            loop.call_soon_threadsafe(out_queue.put_nowait, (kind, payload))
        except RuntimeError:
            return False
        return True

    def _on_submit_text(self, _event: Any = None) -> None:
        txt = self.entry.get().strip()
        if not txt:
            return
        if self._post_net("json", {"type": "input.text.append", "data": {"text": txt}}):
            self.entry.delete(0, "end")
        else:
            self._show_caption("Not sent: backend disconnected. Retry after reconnecting.")

    def _on_stop_clicked(self) -> None:
        self.clear_ink()
        self._post_net("json", {"type": "computer.input.nack", "data": {"scope": "user"}})

    def _wake_live_event(self) -> None:
        ev = self._live_state_event
        loop = self.net_loop
        if ev is not None and loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(ev.set)
            except Exception:
                pass

    def _set_stop_enabled(self, enabled: bool) -> None:
        if getattr(self, "_stop_enabled", None) == enabled:
            return
        self._stop_enabled = enabled
        try:
            if enabled:
                self.stop_btn.configure(state="normal", bg=UI_DANGER, fg="#FFFFFF", activebackground="#B91C1C")
            else:
                self.stop_btn.configure(state="disabled", bg="#162235", fg="#64748B", disabledforeground="#64748B")
        except Exception:
            pass

    def _apply_status_badge(self, lbl: str) -> None:
        self.status_label = lbl
        if self.ui_lang.lower().startswith("zh"):
            text = _UI_ZH.get(lbl, lbl)[:8]
        else:
            text = lbl.upper()[:12]
        if getattr(self, "_badge_text", "") != text:
            self._badge_text = text
            self.state_lbl.configure(text=text)
        low = lbl.lower()
        is_work = low in ("working", "action", "thinking", "planning", "search", "tool")
        if is_work:
            dot_col = UI_ACCENT
        elif low in ("offline", "reconnecting"):
            dot_col = "#EF4444"
        elif low in ("paused", "idle"):
            dot_col = "#94A3B8"
        else:
            dot_col = UI_SUCCESS
        if getattr(self, "_badge_dot", "") != dot_col:
            self._badge_dot = dot_col
            try:
                self.dot_lbl.configure(fg=dot_col)
            except Exception:
                pass
        if is_work and not self.task_active:
            self.task_active = True
            self._set_stop_enabled(True)
        elif not is_work and self.task_active:
            self.task_active = False
            self._set_stop_enabled(False)

    def _apply_live_state(self, on: bool, *, status_hint: str | None = None) -> None:
        self.live_on = bool(on)
        on_txt = "🎙 " + self._tr("Mic ON")
        off_txt = "🔇 " + self._tr("Mic OFF")
        self.mic_btn.configure(
            text=on_txt if self.live_on else off_txt,
            bg="#2563EB" if self.live_on else "#1A2538",
            fg="#FFFFFF" if self.live_on else "#94A3B8",
        )
        if status_hint and not self.task_active:
            self._apply_status_badge(status_hint)
        self._wake_live_event()

    def _toggle_mic(self) -> None:
        new_on = not self.live_on
        if not new_on:
            self._tts.stop()
        self._apply_live_state(new_on, status_hint="Listening" if new_on else "Paused")
        self._post_net("json", {"type": "live.start" if new_on else "live.stop", "data": {}})

    def _request_owned_backend_shutdown(self) -> bool:
        if not self.owns_backend:
            return False
        http_base = self._http_base()
        body = json.dumps({"exclude_session": self.session_id}).encode("utf-8")
        req = urllib.request.Request(
            f"{http_base}/v1/shutdown",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _NO_PROXY_OPENER.open(req, timeout=1.2) as resp:
                return int(getattr(resp, "status", 200)) == 200
        except Exception as exc:
            print(f"[WIN-QUIT] Backend shutdown notice: {exc}", flush=True)
            return False

    def _quit_app(self, *, shutdown_backend: bool = True) -> None:
        self.stop_flag.set()
        self._tts.stop()
        self._wake_live_event()
        if shutdown_backend:
            self._request_owned_backend_shutdown()
        self.root.destroy()

    def _http_base(self) -> str:
        base = self.ws_url.replace("wss://", "https://").replace("ws://", "http://")
        return base.split("/v1/")[0].rstrip("/")

    def _push_settings_to_backend(self, payload: dict[str, Any], device_target: str) -> tuple[bool, str]:
        http_base = self._http_base()
        try:
            req1 = urllib.request.Request(
                f"{http_base}/v1/config",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            _NO_PROXY_OPENER.open(req1, timeout=3.0).read()
            req2 = urllib.request.Request(
                f"{http_base}/v1/device",
                data=json.dumps({"device_target": device_target}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            _NO_PROXY_OPENER.open(req2, timeout=3.0).read()
            return True, ""
        except Exception as exc:
            err_msg = f"Saved locally, but local runtime is offline ({http_base}): {exc}"
            print(f"[WIN-SETTINGS] {err_msg}", flush=True)
            self.ui_queue.put(("status", "Offline"))
            self.ui_queue.put(("say", f"Saved locally — local runtime is offline ({http_base}). Please relaunch 鱼control."))
            return False, err_msg

    def _open_settings_dialog(self) -> None:
        tk = self.tk
        http_base = self._http_base()
        cfg_data: dict[str, Any] = {}
        dev_data: dict[str, Any] = {}
        backend_reachable = False
        try:
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/config", timeout=2.0) as r:
                cfg_data = json.loads(r.read())
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/device", timeout=2.0) as r:
                dev_data = json.loads(r.read())
            backend_reachable = True
        except Exception:
            saved_fallback = _load_saved_win_settings()
            cfg_data = {
                "url": saved_fallback.get("url", ""),
                "model": saved_fallback.get("model", ""),
                "llm": {"dialect": saved_fallback.get("dialect", "deepseek")},
                "asr": {"mode": saved_fallback.get("asr_mode", "local"), "language": saved_fallback.get("asr_language", "")},
            }
            dev_data = {"configured_target": saved_fallback.get("device_target", "windows")}

        sp = self._sp
        win = tk.Toplevel(self.root)
        win.title(self._tr("鱼control 设置"))
        win.configure(bg="#111622")
        win.attributes("-topmost", True)
        _hide_tk_window_from_taskbar(win)
        if callable(getattr(win, "resizable", None)):
            win.resizable(True, True)

        def add_field(label_txt: str, initial: str, *, secret: bool = False) -> Any:
            tk.Label(win, text=self._tr(label_txt), fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=sp(18), pady=(sp(10), sp(2)))
            ent = tk.Entry(win, bg="#1B2335", fg="#F8FAFC", insertbackground="#38BDF8", relief="flat", font=("Segoe UI", 10), show="•" if secret else "")
            ent.pack(fill="x", padx=sp(18), ipady=sp(4))
            if initial:
                ent.insert(0, initial)
            return ent

        llm_sec = cfg_data.get("llm") or {}
        asr_sec = cfg_data.get("asr") or {}
        dialect_var = tk.StringVar(value=str(llm_sec.get("dialect") or "deepseek"))
        tk.Label(win, text="Protocol / API Mode", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=sp(18), pady=(sp(10), sp(2)))
        dial_row = tk.Frame(win, bg="#111622")
        dial_row.pack(fill="x", padx=sp(18))

        _known_default_urls = {
            "",
            "http://127.0.0.1:8000/v1",
            "wss://api.openai.com/v1/realtime",
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
        }
        _known_default_models = {"", "your-vision-model", "gpt-4o-realtime-preview", "gemini-2.0-flash-live-001"}

        url_e: Any = None
        mod_e: Any = None

        def _on_dialect_selected() -> None:
            if url_e is None or mod_e is None:
                return
            sel = dialect_var.get()
            cur_u = url_e.get().strip()
            cur_m = mod_e.get().strip()
            if sel == "openai_realtime":
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "wss://api.openai.com/v1/realtime")
                if cur_m in _known_default_models:
                    mod_e.delete(0, "end")
                    mod_e.insert(0, "gpt-4o-realtime-preview")
            elif sel == "gemini_live":
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")
                if cur_m in _known_default_models:
                    mod_e.delete(0, "end")
                    mod_e.insert(0, "gemini-2.0-flash-live-001")
            else:
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "http://127.0.0.1:8000/v1")

        tk.Radiobutton(dial_row, text="HTTP VLM", variable=dialect_var, value="deepseek", command=_on_dialect_selected, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(dial_row, text="OpenAI Realtime", variable=dialect_var, value="openai_realtime", command=_on_dialect_selected, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=sp(10))
        tk.Radiobutton(dial_row, text="Gemini Live", variable=dialect_var, value="gemini_live", command=_on_dialect_selected, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")

        url_e = add_field("Vision LLM Base URL / Realtime WS URL", str(llm_sec.get("base_url") or cfg_data.get("url") or "http://127.0.0.1:8000/v1"))
        mod_e = add_field("Vision / Realtime Model ID", str(llm_sec.get("model") or cfg_data.get("model") or ""))
        key_e = add_field("Vision LLM API Key (leave blank to keep existing)", "", secret=True)
        asr_mode_var = tk.StringVar(value=str(asr_sec.get("mode") or "local"))
        tk.Label(win, text=self._tr("Speech Recognition (ASR)"), fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=18, pady=(10, 2))
        asr_row = tk.Frame(win, bg="#111622")
        asr_row.pack(fill="x", padx=18)
        tk.Radiobutton(asr_row, text=self._tr("Local (中文 SenseVoice)"), variable=asr_mode_var, value="local", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(asr_row, text=self._tr("Dual (中/英 双引擎)"), variable=asr_mode_var, value="dual", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=12)
        tk.Radiobutton(asr_row, text=self._tr("Remote ASR API"), variable=asr_mode_var, value="http", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        asr_lang_var = tk.StringVar(value=str(asr_sec.get("language") or ""))
        asr_lang_row = tk.Frame(win, bg="#111622")
        asr_lang_row.pack(fill="x", padx=18, pady=(sp(4), 0))
        tk.Label(asr_lang_row, text=self._tr("Recognition language:"), fg="#94A3B8", bg="#111622", font=("Segoe UI", 9)).pack(side="left")
        tk.Radiobutton(asr_lang_row, text=self._tr("Auto"), variable=asr_lang_var, value="", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=(sp(8), 0))
        tk.Radiobutton(asr_lang_row, text=self._tr("中文"), variable=asr_lang_var, value="zh", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=sp(8))
        tk.Radiobutton(asr_lang_row, text=self._tr("English"), variable=asr_lang_var, value="en", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        asr_key_e = add_field("Remote ASR API Key (optional)", "", secret=True)

        tgt_var = tk.StringVar(value="android" if dev_data.get("configured_target") == "android" else "windows")
        tk.Label(win, text=self._tr("Control Target"), fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=18, pady=(10, 2))
        tgt_row = tk.Frame(win, bg="#111622")
        tgt_row.pack(fill="x", padx=18)
        tk.Radiobutton(tgt_row, text="🪟 " + self._tr("Windows Desktop"), variable=tgt_var, value="windows", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(tgt_row, text="📱 " + self._tr("Android Phone (ADB)"), variable=tgt_var, value="android", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=12)

        vcur_var = tk.StringVar(value="1" if self.virtual_cursor_enabled else "0")
        vcur_row = tk.Frame(win, bg="#111622")
        vcur_row.pack(fill="x", padx=sp(18), pady=(sp(6), 0))
        tk.Radiobutton(vcur_row, text="↖ " + self._tr("Virtual AI Cursor ON"), variable=vcur_var, value="1", bg="#111622", fg="#38BDF8", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(vcur_row, text=self._tr("Virtual Cursor OFF"), variable=vcur_var, value="0", bg="#111622", fg="#94A3B8", selectcolor="#1E293B").pack(side="left", padx=12)

        tts_var = tk.StringVar(value="1" if self.tts_enabled else "0")
        tts_row = tk.Frame(win, bg="#111622")
        tts_row.pack(fill="x", padx=sp(18), pady=(sp(6), 0))
        tk.Label(tts_row, text=self._tr("Voice replies (TTS)") + ":", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9)).pack(side="left")
        tk.Radiobutton(tts_row, text=self._tr("OFF"), variable=tts_var, value="0", bg="#111622", fg="#94A3B8", selectcolor="#1E293B").pack(side="left", padx=(sp(6), 0))
        tk.Radiobutton(tts_row, text=self._tr("ON (Windows SAPI)"), variable=tts_var, value="1", bg="#111622", fg="#38BDF8", selectcolor="#1E293B").pack(side="left", padx=sp(6))

        ui_lang_var = tk.StringVar(value=self.ui_lang)
        lang_row = tk.Frame(win, bg="#111622")
        lang_row.pack(fill="x", padx=sp(18), pady=(sp(6), 0))
        tk.Label(lang_row, text=self._tr("Interface language") + ":", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9)).pack(side="left")
        tk.Radiobutton(lang_row, text="English", variable=ui_lang_var, value="en", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=(sp(8), 0))
        tk.Radiobutton(lang_row, text="中文", variable=ui_lang_var, value="zh-CN", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=sp(8))

        theme_var = tk.StringVar(value=self.theme_pref)
        theme_row = tk.Frame(win, bg="#111622")
        theme_row.pack(fill="x", padx=sp(18), pady=(sp(6), 0))
        tk.Label(theme_row, text=self._tr("Appearance") + ":", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9)).pack(side="left")
        for _val, _lbl in (("auto", "Auto"), ("dark", "Dark"), ("light", "Light"), ("glass", "Clear Glass")):
            tk.Radiobutton(theme_row, text=self._tr(_lbl), variable=theme_var, value=_val, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=(sp(6), 0))

        cap_sec = cfg_data.get("capture") if isinstance(cfg_data.get("capture"), dict) else {}
        cap_edge_e = add_field(
            "Capture max edge (640-3840)",
            str(cap_sec.get("max_edge") if cap_sec.get("max_edge") is not None else self.max_edge),
        )
        cap_quality_e = add_field(
            "Capture JPEG quality (30-95)",
            str(cap_sec.get("jpeg_quality") if cap_sec.get("jpeg_quality") is not None else self.jpeg_quality),
        )
        cur_mode = str(cap_sec.get("mode") or self.capture_mode or "primary").lower()
        try:
            cur_disp = int(cap_sec.get("display") if cap_sec.get("display") is not None else self.capture_display)
        except (TypeError, ValueError):
            cur_disp = 0
        cap_sel = f"display:{cur_disp}" if cur_mode == "display" else cur_mode
        cap_mode_var = tk.StringVar(value=cap_sel)
        tk.Label(win, text=self._tr("Screen Capture Source"), fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=sp(18), pady=(sp(10), 2))
        cap_row = tk.Frame(win, bg="#111622")
        cap_row.pack(fill="x", padx=sp(18))
        tk.Radiobutton(cap_row, text=self._tr("Primary"), variable=cap_mode_var, value="primary", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(cap_row, text=self._tr("Active Window"), variable=cap_mode_var, value="active_window", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=sp(10))
        try:
            from skydive_agent.actions.windows_executor import list_windows_monitors

            mon_count = max(1, len(list_windows_monitors()))
        except Exception:
            mon_count = 1
        for mi in range(min(mon_count, 4)):
            tk.Radiobutton(cap_row, text=f"Monitor {mi + 1}", variable=cap_mode_var, value=f"display:{mi}", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=sp(6))

        status_notice_lbl = tk.Label(
            win,
            text="" if backend_reachable else f"⚠ Local runtime is offline ({http_base}). Settings will be saved locally until backend starts.",
            fg="#FCA5A5",
            bg="#111622",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=sp(460),
        )
        status_notice_lbl.pack(fill="x", padx=sp(18), pady=(sp(8), 0))

        btn_row = tk.Frame(win, bg="#111622")
        btn_row.pack(fill="x", padx=sp(18), pady=sp(14))

        def save_all() -> None:
            clean_url = _clean_ascii_field(url_e.get())
            clean_model = _clean_ascii_field(mod_e.get())
            clean_key = _clean_ascii_field(key_e.get())
            clean_asr_key = _clean_ascii_field(asr_key_e.get())
            self.virtual_cursor_enabled = vcur_var.get() == "1"
            if not self.virtual_cursor_enabled:
                self._clear_virtual_cursor()
            self.tts_enabled = tts_var.get() == "1"
            if not self.tts_enabled:
                self._tts.stop()
            self.ui_lang = ui_lang_var.get()
            self.theme_pref = theme_var.get()
            cap_payload: dict[str, Any] = {}
            edge_txt = str(cap_edge_e.get()).strip()
            quality_txt = str(cap_quality_e.get()).strip()
            try:
                if edge_txt:
                    cap_payload["max_edge"] = int(edge_txt)
                if quality_txt:
                    cap_payload["jpeg_quality"] = int(quality_txt)
            except ValueError:
                status_notice_lbl.configure(text="⚠ Capture values must be integers: max edge 640-3840, JPEG quality 30-95.")
                return
            payload: dict[str, Any] = {
                "dialect": dialect_var.get(),
                "url": clean_url,
                "model": clean_model,
                "virtual_cursor": self.virtual_cursor_enabled,
                "asr": {"mode": asr_mode_var.get(), "language": asr_lang_var.get()},
            }
            if clean_key:
                payload["token"] = clean_key
            if clean_asr_key:
                payload["asr"]["api_key"] = clean_asr_key
            sel_cap = cap_mode_var.get()
            if sel_cap.startswith("display:"):
                cap_payload["mode"] = "display"
                try:
                    cap_payload["display"] = int(sel_cap.split(":", 1)[1])
                except ValueError:
                    cap_payload["display"] = 0
                self.capture_mode = "display"
                self.capture_display = int(cap_payload["display"])
            else:
                cap_payload["mode"] = sel_cap if sel_cap in ("primary", "active_window") else "primary"
                self.capture_mode = cap_payload["mode"]
            if cap_payload:
                payload["capture"] = cap_payload
            persist_rec: dict[str, Any] = {
                "dialect": dialect_var.get(),
                "url": clean_url,
                "model": clean_model,
                "asr_mode": asr_mode_var.get(),
                "asr_language": asr_lang_var.get(),
                "device_target": tgt_var.get(),
                "virtual_cursor": self.virtual_cursor_enabled,
                "tts_enabled": self.tts_enabled,
                "capture_mode": self.capture_mode,
                "capture_display": self.capture_display,
                "ui_lang": self.ui_lang,
                "theme": self.theme_pref,
            }
            if clean_key:
                persist_rec["token"] = clean_key
            if clean_asr_key:
                persist_rec["asr_api_key"] = clean_asr_key
            if "max_edge" in cap_payload:
                persist_rec["capture_max_edge"] = cap_payload["max_edge"]
            if "jpeg_quality" in cap_payload:
                persist_rec["capture_jpeg_quality"] = cap_payload["jpeg_quality"]
            _save_win_settings(persist_rec)
            self._apply_theme()
            self._refresh_ui_language()
            ok, err_msg = self._push_settings_to_backend(payload, tgt_var.get())
            if ok:
                self._sync_runtime_config_from_backend()
                win.destroy()
            else:
                status_notice_lbl.configure(text=f"⚠ {err_msg}")

        def _restart_as_admin() -> None:
            # Hand off the already-running brain to an elevated launcher instead of shutting it down
            # (old behaviour caused the new UI to reconnect forever against a dead backend).
            marker_path: Path | None = None
            launcher = Path(__file__).resolve().with_name("launch_miniskydive.py")
            if sys.platform == "win32" and launcher.is_file():
                base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "MiniSkydive" / "logs"
                marker_path = base / ".admin_handoff"
                try:
                    marker_path.parent.mkdir(parents=True, exist_ok=True)
                    marker_path.write_text(str(os.getpid()), encoding="utf-8")
                except OSError:
                    marker_path = None
                pyw = Path(sys.executable)
                sibling_pyw = pyw.with_name("pythonw.exe")
                if sibling_pyw.is_file():
                    pyw = sibling_pyw
                ok = relaunch_windows_as_admin(executable=str(pyw), args=[str(launcher), "--adopt-backend"])
            else:
                ok = relaunch_windows_as_admin()
            if ok:
                win.destroy()
                self._quit_app(shutdown_backend=False)
            else:
                if marker_path is not None:
                    try:
                        marker_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                status_notice_lbl.configure(text="⚠ UAC elevation was cancelled or unavailable.")

        tk.Button(btn_row, text=self._tr("Open Web Mirror"), command=lambda: webbrowser.open(f"{http_base}/console"), bg="#1E293B", fg="#E2E8F0", relief="flat", padx=sp(10), pady=sp(5)).pack(side="left")
        if sys.platform == "win32" and not is_windows_admin_or_high_integrity():
            tk.Button(btn_row, text="🛡 " + self._tr("Restart as Admin"), command=_restart_as_admin, bg="#334155", fg="#FDE047", relief="flat", padx=sp(10), pady=sp(5)).pack(side="left", padx=(sp(8), 0))
        tk.Button(btn_row, text=self._tr("Save & Apply"), command=save_all, bg="#0284C7", fg="#FFFFFF", relief="flat", font=("Segoe UI", 9, "bold"), padx=sp(14), pady=sp(5)).pack(side="right")
        tk.Button(btn_row, text=self._tr("Close"), command=win.destroy, bg="#1E293B", fg="#CBD5E1", relief="flat", padx=sp(10), pady=sp(5)).pack(side="right", padx=(0, sp(8)))

        # Auto-fit dialog height/width after packing so High-DPI (125%–200%) never clips bottom buttons
        win.update_idletasks()
        req_w = int(getattr(win, "winfo_reqwidth", lambda: 0)() or 0)
        req_h = int(getattr(win, "winfo_reqheight", lambda: 0)() or 0)
        dlg_w = min(max(380, self.screen_w - sp(40)), max(sp(520), req_w + sp(24)))
        dlg_h = min(max(360, self.screen_h - sp(40)), max(sp(440), req_h + sp(20)))
        dx = max(20, (self.screen_w - dlg_w) // 2)
        dy = max(20, (self.screen_h - dlg_h) // 2)
        win.geometry(f"{dlg_w}x{dlg_h}+{dx}+{dy}")
        if callable(getattr(win, "minsize", None)):
            win.minsize(min(dlg_w, sp(480)), min(dlg_h, req_h + sp(12) if req_h else dlg_h))
        if callable(getattr(win, "lift", None)):
            win.lift()

    def clear_ink(self) -> None:
        self.canvas.delete("all")
        self._ink_items.clear()
        self._caption_ids.clear()
        self._caption_expiry = 0.0
        self._cursor_item_ids.clear()
        self._cursor_expiry = 0.0

    def _clear_virtual_cursor(self) -> None:
        if self._cursor_item_ids:
            old_set = set(self._cursor_item_ids)
            for cid in self._cursor_item_ids:
                self.canvas.delete(cid)
            self._ink_items = [(ids, exp) for ids, exp in self._ink_items if not old_set.intersection(ids)]
            self._cursor_item_ids.clear()
        self._cursor_expiry = 0.0

    def _move_virtual_cursor(self, px: int, py: int, verb: str = "move") -> None:
        if not self.virtual_cursor_enabled:
            return
        tx = float(max(0, min(self.screen_w - 1, int(px))))
        ty = float(max(0, min(self.screen_h - 1, int(py))))
        self._cursor_target = (tx, ty)
        self._cursor_verb = verb
        self._cursor_expiry = time.monotonic() + 3.2
        self._render_virtual_cursor_step()

    def _render_virtual_cursor_step(self) -> None:
        if not self.virtual_cursor_enabled or self._cursor_expiry <= 0.0:
            return
        cx, cy = self._cursor_pos
        tx, ty = self._cursor_target
        nx = cx + (tx - cx) * 0.45
        ny = cy + (ty - cy) * 0.45
        if abs(tx - nx) < 1.0 and abs(ty - ny) < 1.0:
            nx, ny = tx, ty
        self._cursor_pos = (nx, ny)
        ix, iy = int(round(nx)), int(round(ny))

        is_click = self._cursor_verb in ("click", "double_click", "right_click", "drag")
        col = "#22D3EE" if is_click else "#38BDF8"

        # Reuse the 5 canvas items in place on real Tk canvases: delete/recreate at
        # 25 fps caused visible flicker of the overlay cursor.
        if (
            self._cursor_item_ids
            and len(self._cursor_item_ids) == 5
            and hasattr(self.canvas, "coords")
            and hasattr(self.canvas, "itemconfigure")
        ):
            l1, l2, l3, rid, tid = self._cursor_item_ids
            try:
                self.canvas.coords(l1, ix, iy, ix + 5, iy + 16)
                self.canvas.coords(l2, ix, iy, ix + 15, iy + 6)
                self.canvas.coords(l3, ix, iy, ix + 13, iy + 13)
                self.canvas.coords(tid, ix + 16, iy + 14)
                self.canvas.itemconfigure(tid, text="AI", fill="#FFFFFF")
                bbox = self.canvas.bbox(tid) or (ix + 16, iy + 14, ix + 34, iy + 28)
                self.canvas.coords(rid, bbox[0] - 5, bbox[1] - 2, bbox[2] + 5, bbox[3] + 2)
                self.canvas.itemconfigure(l1, fill=col, width=3)
                self.canvas.itemconfigure(l2, fill=col, width=3)
                self.canvas.itemconfigure(l3, fill=col, width=2)
                self.canvas.itemconfigure(rid, fill="#0284C7" if not is_click else "#0EA5E9", outline=col)
                self._ink_items = [
                    (ids, exp) for ids, exp in self._ink_items if ids != self._cursor_item_ids
                ]
                self._ink_items.append((self._cursor_item_ids, self._cursor_expiry))
                return
            except Exception:
                pass

        if self._cursor_item_ids:
            old_set = set(self._cursor_item_ids)
            for cid in self._cursor_item_ids:
                self.canvas.delete(cid)
            self._ink_items = [(ids, exp) for ids, exp in self._ink_items if not old_set.intersection(ids)]
            self._cursor_item_ids.clear()
        # Vector pointer chevron + shaft using `create_line` + `"AI"` callout badge
        l1 = self.canvas.create_line(ix, iy, ix + 5, iy + 16, fill=col, width=3)
        l2 = self.canvas.create_line(ix, iy, ix + 15, iy + 6, fill=col, width=3)
        l3 = self.canvas.create_line(ix, iy, ix + 13, iy + 13, fill=col, width=2)
        tid = self.canvas.create_text(ix + 16, iy + 14, text="AI", fill="#FFFFFF", font=("Segoe UI", 8, "bold"), anchor="nw")
        bbox = self.canvas.bbox(tid) or (ix + 16, iy + 14, ix + 34, iy + 28)
        rid = self.canvas.create_rectangle(
            bbox[0] - 5, bbox[1] - 2, bbox[2] + 5, bbox[3] + 2,
            fill="#0284C7" if not is_click else "#0EA5E9",
            outline=col,
            width=1,
        )
        self.canvas.tag_lower(rid, tid)
        ids = [l1, l2, l3, rid, tid]
        self._cursor_item_ids = ids
        self._ink_items.append((ids, self._cursor_expiry))

    def _show_caption(self, text: str, ttl_ms: int = 6500) -> None:
        for cid in self._caption_ids:
            self.canvas.delete(cid)
        self._caption_ids.clear()
        if not text.strip():
            return
        cx = self.screen_w // 2
        cy = self.screen_h - 148
        tid = self.canvas.create_text(
            cx,
            cy,
            text=text.strip(),
            fill="#F8FAFC",
            font=("Segoe UI", 13, "bold"),
            width=min(760, self.screen_w - 120),
            justify="center",
        )
        bbox = self.canvas.bbox(tid) or (cx - 160, cy - 20, cx + 160, cy + 20)
        pad_x, pad_y = 20, 11
        rid = self.canvas.create_rectangle(
            bbox[0] - pad_x,
            bbox[1] - pad_y,
            bbox[2] + pad_x,
            bbox[3] + pad_y,
            fill="#0F172A",
            outline="#38BDF8",
            width=1,
        )
        self.canvas.tag_lower(rid, tid)
        self._caption_ids = [rid, tid]
        self._caption_expiry = time.monotonic() + max(2.0, min(20.0, ttl_ms / 1000.0))

    def _apply_ink(self, data: dict[str, Any]) -> None:
        shape = str(data.get("shape", "")).lower()
        if shape == "clear":
            self.clear_ink()
            return
        params = data.get("params") or {}
        raw_ttl = int(data.get("ttl_ms") or 10_000)
        eff_ttl_s = min(20.0, max(2.0, (raw_ttl if raw_ttl > 0 else 10_000) / 1000.0))
        expiry = time.monotonic() + eff_ttl_s

        if shape == "caption":
            self._show_caption(str(params.get("text", "")), int(eff_ttl_s * 1000))
            return

        color = _resolve_hex_color(data.get("color"), "#FFB547" if shape == "marker" else "#FF685C")
        fw = float(params.get("frame_w") or self.screen_w)
        fh = float(params.get("frame_h") or self.screen_h)

        if shape == "label":
            txt = str(params.get("text", "")).strip()
            if not txt:
                return
            nx = params.get("nx")
            ny = params.get("ny")
            if nx is not None and ny is not None:
                lx, ly = int(float(nx) * self.screen_w), int(float(ny) * self.screen_h)
            else:
                lx = int(float(params.get("x", 0)) / max(1.0, fw) * self.screen_w)
                ly = int(float(params.get("y", 0)) / max(1.0, fh) * self.screen_h)
            tid = self.canvas.create_text(lx, ly, text=txt, fill="#FFFFFF", font=("Segoe UI", 12, "bold"), anchor="nw")
            bbox = self.canvas.bbox(tid) or (lx, ly, lx + 80, ly + 24)
            rid = self.canvas.create_rectangle(
                bbox[0] - 10, bbox[1] - 5, bbox[2] + 10, bbox[3] + 5, fill="#111827", outline=color, width=2
            )
            self.canvas.tag_lower(rid, tid)
            self._extend_and_record([rid, tid], expiry)
            return

        npts = params.get("norm_points") or []
        pts: list[int] = []
        if npts:
            for pair in npts:
                if len(pair) >= 2:
                    pts.extend((int(float(pair[0]) * self.screen_w), int(float(pair[1]) * self.screen_h)))
        else:
            for pair in params.get("points") or []:
                if len(pair) >= 2:
                    pts.extend((
                        int(float(pair[0]) / max(1.0, fw) * self.screen_w),
                        int(float(pair[1]) / max(1.0, fh) * self.screen_h),
                    ))
        if len(pts) >= 4:
            width = max(2, int(round(float(params.get("width") or (22 if shape == "marker" else 5)))))
            lid = self.canvas.create_line(*pts, fill=color, width=width, capstyle="round", joinstyle="round", smooth=True)
            self._extend_and_record([lid], expiry)

    def _extend_and_record(self, ids: list[int], expiry: float) -> None:
        self._ink_items = [(old_ids, max(old_exp, expiry)) for old_ids, old_exp in self._ink_items]
        self._ink_items.append((ids, expiry))

    def _show_ripple(self, px: int, py: int) -> None:
        r = 18
        oid = self.canvas.create_oval(px - r, py - r, px + r, py + r, outline="#22D3EE", width=2)
        self._ink_items.append(([oid], time.monotonic() + 0.45))

    def _ui_tick(self) -> None:
        now = time.monotonic()
        # Drain incoming events from network thread
        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self._apply_status_badge(str(payload))
            elif kind == "live_state":
                if isinstance(payload, dict):
                    self._apply_live_state(bool(payload.get("on", False)), status_hint=payload.get("status_hint"))
                else:
                    self._apply_live_state(bool(payload), status_hint="Listening" if payload else "Paused")
            elif kind == "task_update":
                if isinstance(payload, dict):
                    self._record_task(payload)
            elif kind == "session_created":
                was_active = bool(payload)
                self.task_active = False
                self._set_stop_enabled(False)
                self._apply_status_badge("Interrupted" if was_active else ("Listening" if self.live_on else "Paused"))
            elif kind == "ink":
                self._apply_ink(payload)
            elif kind == "say":
                text = str(payload)
                self._show_caption(text, 7000)
                if self.tts_enabled:
                    self._tts.speak(text)
            elif kind == "ripple":
                self._show_ripple(int(payload[0]), int(payload[1]))
            elif kind == "cursor":
                self._move_virtual_cursor(int(payload[0]), int(payload[1]), str(payload[2]))

        # Auto-expire on-screen drawings, virtual cursor & captions
        if self._ink_items:
            keep: list[tuple[list[int], float]] = []
            cursor_set = set(self._cursor_item_ids)
            for ids, exp in self._ink_items:
                if now >= exp:
                    for cid in ids:
                        self.canvas.delete(cid)
                    if cursor_set and cursor_set.intersection(ids):
                        self._cursor_item_ids.clear()
                        self._cursor_expiry = 0.0
                else:
                    keep.append((ids, exp))
            self._ink_items = keep

        if self._cursor_item_ids and now < self._cursor_expiry:
            cx, cy = self._cursor_pos
            tx, ty = self._cursor_target
            if abs(tx - cx) >= 1.0 or abs(ty - cy) >= 1.0:
                self._render_virtual_cursor_step()
        elif self._cursor_item_ids and now >= self._cursor_expiry:
            self._clear_virtual_cursor()

        if self._caption_ids and now >= self._caption_expiry:
            for cid in self._caption_ids:
                self.canvas.delete(cid)
            self._caption_ids.clear()

        if sys.platform != "win32":
            self._refresh_overlay_platform_mask()

        if not self.stop_flag.is_set():
            self.root.after(40, self._ui_tick)

    def _hydrate_saved_settings_to_backend(self) -> None:
        saved = _load_saved_win_settings()
        if not saved:
            return
        http_base = self._http_base()
        cfg_payload: dict[str, Any] = {}
        if saved.get("dialect"):
            cfg_payload["dialect"] = str(saved["dialect"])
        if saved.get("url"):
            cfg_payload["url"] = _clean_ascii_field(str(saved["url"]))
        if saved.get("model"):
            cfg_payload["model"] = _clean_ascii_field(str(saved["model"]))
        if saved.get("token"):
            cfg_payload["token"] = _clean_ascii_field(str(saved["token"]))
        if "virtual_cursor" in saved:
            cfg_payload["virtual_cursor"] = bool(saved["virtual_cursor"])
        asr_sec: dict[str, Any] = {}
        if saved.get("asr_mode"):
            asr_sec["mode"] = str(saved["asr_mode"])
        if "asr_language" in saved:
            asr_sec["language"] = str(saved["asr_language"] or "")
        if saved.get("asr_api_key"):
            asr_sec["api_key"] = _clean_ascii_field(str(saved["asr_api_key"]))
        if asr_sec:
            cfg_payload["asr"] = asr_sec
        cap_sec: dict[str, Any] = {}
        if saved.get("capture_max_edge") is not None:
            cap_sec["max_edge"] = saved["capture_max_edge"]
        if saved.get("capture_jpeg_quality") is not None:
            cap_sec["jpeg_quality"] = saved["capture_jpeg_quality"]
        if saved.get("capture_mode"):
            cap_sec["mode"] = str(saved["capture_mode"])
        if saved.get("capture_display") is not None:
            cap_sec["display"] = saved["capture_display"]
        if cap_sec:
            cfg_payload["capture"] = cap_sec
        try:
            if cfg_payload:
                req1 = urllib.request.Request(
                    f"{http_base}/v1/config",
                    data=json.dumps(cfg_payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                _NO_PROXY_OPENER.open(req1, timeout=3.0).read()
            if saved.get("device_target"):
                req2 = urllib.request.Request(
                    f"{http_base}/v1/device",
                    data=json.dumps({"device_target": str(saved["device_target"])}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                _NO_PROXY_OPENER.open(req2, timeout=3.0).read()
        except Exception as exc:
            print(f"[WIN-SETTINGS] Startup hydrate warning: {exc}", flush=True)

    def _sync_runtime_config_from_backend(self) -> None:
        """Apply `/v1/config` runtime settings (`virtual_cursor`, `capture.max_edge` / `capture.jpeg_quality`)."""
        http_base = self._http_base()
        try:
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/config", timeout=2.0) as r:
                cfg = json.loads(r.read())
        except Exception as exc:
            print(f"[WIN-CONFIG] config sync skipped: {exc}", flush=True)
            return
        if not isinstance(cfg, dict):
            return
        if isinstance(cfg.get("virtual_cursor"), bool):
            self.virtual_cursor_enabled = bool(cfg["virtual_cursor"])
        cap = cfg.get("capture")
        if not isinstance(cap, dict):
            return
        try:
            if cap.get("max_edge") is not None:
                self.max_edge = max(640, min(3840, int(cap["max_edge"])))
        except (TypeError, ValueError):
            pass
        try:
            if cap.get("jpeg_quality") is not None:
                self.jpeg_quality = max(30, min(95, int(cap["jpeg_quality"])))
        except (TypeError, ValueError):
            pass
        if isinstance(cap.get("mode"), str) and cap["mode"].strip().lower() in ("primary", "active_window", "display"):
            self.capture_mode = cap["mode"].strip().lower()
        try:
            if cap.get("display") is not None:
                self.capture_display = max(0, min(8, int(cap["display"])))
        except (TypeError, ValueError):
            pass

    async def _network_main(self) -> None:
        import websockets

        _ensure_loopback_no_proxy()
        self.net_loop = asyncio.get_running_loop()
        self._live_state_event = asyncio.Event()
        seq = 0
        t0 = time.monotonic()
        last_net_error: str | None = None

        while not self.stop_flag.is_set():
            try:
                await asyncio.to_thread(self._hydrate_saved_settings_to_backend)
                await asyncio.to_thread(self._sync_runtime_config_from_backend)
                async with websockets.connect(self.ws_url, max_size=24 * 1024 * 1024) as ws:
                    self.ui_queue.put(("status", "Listening" if self.live_on else "Paused"))
                    await ws.send(json.dumps({
                        "type": "session.create",
                        "id": "win_init",
                        "ts": 0.0,
                        "data": {
                            "client": "鱼control-Windows/1.0",
                            "mode": "drive",
                            "modes": ["drive", "dry-run"],
                            "drive_consent": True,
                            "live": bool(self.live_on),
                            "capabilities": ["fresh_frame", "virtual_cursor"],
                            "displays": [{
                                "id": 1,
                                "width_pt": self.screen_w,
                                "height_pt": self.screen_h,
                                "scale": 1.0,
                                "origin": [0, 0],
                            }],
                        },
                    }))
                    if self.live_on:
                        await ws.send(json.dumps({"type": "live.start", "id": "win_live", "ts": 0.0, "data": {}}))
                    else:
                        await ws.send(json.dumps({"type": "live.stop", "id": "win_live_stop", "ts": 0.0, "data": {}}))
                    # Keep pending input scoped to this socket.
                    out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
                    self.out_queue = out_queue

                    latest_sent_frame: dict[str, ScreenFrame | None] = {"frame": None}

                    async def sender_loop() -> None:
                        while not self.stop_flag.is_set():
                            kind, payload = await out_queue.get()
                            if kind == "json":
                                await ws.send(json.dumps(payload))
                            elif kind == "bytes":
                                await ws.send(payload)

                    async def screen_loop() -> None:
                        nonlocal seq
                        prev_gray: np.ndarray | None = None
                        last_emit = 0.0
                        while not self.stop_flag.is_set():
                            # When Live is paused, upload at most one silent baseline frame (`change_ratio=0.0`)
                            # so manual text tasks have an initial screen reference, then suspend passive capture
                            # until Live is resumed (on-demand `media.frame.request` remains active!).
                            if not self.live_on and latest_sent_frame["frame"] is not None:
                                prev_gray = None
                                assert self._live_state_event is not None
                                self._live_state_event.clear()
                                if not self.live_on and not self.stop_flag.is_set():
                                    try:
                                        await asyncio.wait_for(self._live_state_event.wait(), timeout=0.5)
                                    except TimeoutError:
                                        pass
                                continue
                            await asyncio.sleep(0.24)
                            try:
                                frame = await asyncio.to_thread(
                                    capture_windows_screen,
                                    max_edge=self.max_edge,
                                    jpeg_quality=self.jpeg_quality,
                                    seq=seq + 1,
                                    capture_mode=self.capture_mode,
                                    capture_display=self.capture_display,
                                )
                            except Exception:
                                continue
                            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
                                gray = np.asarray(im.convert("L").resize((64, 36)), dtype=np.int16)
                            now = time.monotonic()
                            if not self.live_on:
                                ratio = 0.0
                            else:
                                ratio = _compute_masked_screen_diff(prev_gray, gray)
                                if prev_gray is not None and ratio < 0.005 and (now - last_emit) < 2.0:
                                    continue
                            prev_gray = gray
                            last_emit = now
                            seq += 1
                            latest_sent_frame["frame"] = frame
                            pkt = MEDIA_HEADER.pack(1, now - t0, seq) + frame.jpeg_bytes
                            await ws.send(pkt)
                            await ws.send(json.dumps({
                                "type": "media.frame.meta",
                                "data": {
                                    "seq": seq,
                                    "display": 1,
                                    "width": frame.width,
                                    "height": frame.height,
                                    "change_ratio": round(ratio, 4),
                                },
                            }))

                    async def mic_loop() -> None:
                        try:
                            import sounddevice as sd
                        except ImportError:
                            return
                        loop = asyncio.get_running_loop()
                        aud_seq = 0
                        # Safe Windows speaker peak-meter polling (pycaw/CoreAudio) for media echo gating.
                        # Avoid soundcard/WASAPI loopback here: its cffi backend can crash Python 3.13.
                        loopback_stop = threading.Event()

                        def _loopback_worker() -> None:
                            try:
                                from comtypes import CLSCTX_ALL, POINTER, cast
                                from pycaw.pycaw import AudioUtilities, IAudioMeterInformation

                                device = AudioUtilities.GetSpeakers()
                                iface = device._dev.Activate(IAudioMeterInformation._iid_, CLSCTX_ALL, None)
                                meter = cast(iface, POINTER(IAudioMeterInformation))
                                while not loopback_stop.is_set() and not self.stop_flag.is_set():
                                    self._echo_gate.feed_playback_peak(float(meter.GetPeakValue()))
                                    time.sleep(0.06)
                            except Exception as exc:
                                print(f"[WIN-AUDIO] Speaker peak meter unavailable: {type(exc).__name__}: {exc}", flush=True)

                        threading.Thread(target=_loopback_worker, daemon=True).start()
                        # Probe compatible Windows WASAPI / DirectSound sample rates cleanly (24kHz -> device default -> 48k -> 44.1k -> 16k)
                        candidate_rates: list[int] = [24000]
                        try:
                            dev_info = sd.query_devices(kind="input")
                            if isinstance(dev_info, dict) and dev_info.get("default_samplerate"):
                                dr = int(round(float(dev_info["default_samplerate"])))
                                if dr > 0 and dr not in candidate_rates:
                                    candidate_rates.append(dr)
                        except Exception:
                            pass
                        for r_fallback in (48000, 44100, 16000):
                            if r_fallback not in candidate_rates:
                                candidate_rates.append(r_fallback)

                        warned_unavailable = False
                        while not self.stop_flag.is_set():
                            # Release OS microphone stream completely whenever Live is OFF / paused
                            if not self.live_on:
                                assert self._live_state_event is not None
                                self._live_state_event.clear()
                                if not self.live_on and not self.stop_flag.is_set():
                                    try:
                                        await asyncio.wait_for(self._live_state_event.wait(), timeout=0.5)
                                    except TimeoutError:
                                        pass
                                continue

                            audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=48)

                            def cb(indata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
                                if self.live_on and not self.stop_flag.is_set():
                                    data = bytes(indata)
                                    try:
                                        loop.call_soon_threadsafe(audio_q.put_nowait, data)
                                    except Exception:
                                        pass

                            opened_rate: int | None = None
                            last_exc: Exception | None = None
                            for rate_try in candidate_rates:
                                if not self.live_on or self.stop_flag.is_set():
                                    break
                                try:
                                    blk = max(256, int(round(rate_try * 0.04)))
                                    with sd.RawInputStream(samplerate=rate_try, blocksize=blk, channels=1, dtype="int16", callback=cb):
                                        opened_rate = rate_try
                                        warned_unavailable = False
                                        while self.live_on and not self.stop_flag.is_set():
                                            try:
                                                pcm = await asyncio.wait_for(audio_q.get(), timeout=0.12)
                                            except TimeoutError:
                                                continue
                                            if not self.live_on:
                                                break
                                            if self._tts.busy.is_set():
                                                # Drop microphone audio while speaking so the assistant's own voice is never transcribed.
                                                while not audio_q.empty():
                                                    try:
                                                        audio_q.get_nowait()
                                                    except asyncio.QueueEmpty:
                                                        break
                                                await asyncio.sleep(0.02)
                                                continue
                                            if opened_rate != 24000:
                                                pcm = resample_pcm16(pcm, opened_rate, 24000)
                                            if not self._echo_gate.should_pass_mic(pcm):
                                                continue
                                            aud_seq += 1
                                            pkt = MEDIA_HEADER.pack(2, time.monotonic() - t0, aud_seq) + pcm
                                            await ws.send(pkt)
                                    break
                                except asyncio.CancelledError:
                                    raise
                                except Exception as exc:
                                    last_exc = exc
                            if opened_rate is None and self.live_on and not self.stop_flag.is_set():
                                if not warned_unavailable:
                                    warned_unavailable = True
                                    print(f"[WIN-AUDIO] Microphone stream unavailable: {last_exc}", flush=True)
                                    self.ui_queue.put(("say", "Microphone unavailable — check Windows Privacy → Microphone settings."))
                                await asyncio.sleep(2.0)

                    tasks = [
                        asyncio.create_task(sender_loop()),
                        asyncio.create_task(screen_loop()),
                        asyncio.create_task(mic_loop()),
                    ]
                    try:
                        async for raw in ws:
                            if not isinstance(raw, str):
                                continue
                            msg = json.loads(raw)
                            etype = msg.get("type", "")
                            d = msg.get("data") or {}
                            if etype == "session.created":
                                self.session_id = str(d.get("session") or "")
                                self.ui_queue.put(("session_created", bool(self.task_active)))
                            elif etype == "live.state":
                                on_val = bool(d.get("on", False))
                                self.live_on = on_val
                                if self._live_state_event is not None:
                                    self._live_state_event.set()
                                self.ui_queue.put(("live_state", {"on": on_val, "status_hint": "Listening" if on_val else "Paused"}))
                            elif etype == "computer.label.updated":
                                lbl = d.get("detail") or d.get("label") or ("Listening" if self.live_on else "Paused")
                                if not self.live_on and str(lbl).lower() in ("idle", "listening"):
                                    lbl = "Paused"
                                self.ui_queue.put(("status", lbl))
                            elif etype == "live.activity":
                                if d.get("active"):
                                    self.ui_queue.put(("status", "Hearing"))
                            elif etype == "live.transcript":
                                t_txt = str(d.get("text") or "").strip()
                                if t_txt:
                                    self.ui_queue.put(("say", f"🎙 {t_txt}"))
                            elif etype == "ink.draw":
                                self.ui_queue.put(("ink", d))
                            elif etype == "say":
                                self.ui_queue.put(("say", d.get("text", "")))
                            elif etype in ("task.updated", "task.outcome"):
                                self.ui_queue.put(("task_update", d))
                            elif etype == "cursor.move":
                                nx_val = d.get("nx")
                                ny_val = d.get("ny")
                                if isinstance(nx_val, (int, float)) and isinstance(ny_val, (int, float)):
                                    cx = int(float(nx_val) * self.screen_w)
                                    cy = int(float(ny_val) * self.screen_h)
                                    self.ui_queue.put(("cursor", (cx, cy, str(d.get("verb") or "move"))))
                            elif etype == "error":
                                err_msg = str(d.get("message") or "").strip()
                                if err_msg:
                                    self.ui_queue.put(("say", err_msg[:180]))
                            elif etype == "media.frame.request":
                                req_id = d.get("request_id", "")
                                try:
                                    seq += 1
                                    fresh = await asyncio.to_thread(
                                        capture_windows_screen,
                                        max_edge=self.max_edge,
                                        jpeg_quality=self.jpeg_quality,
                                        seq=seq,
                                        capture_mode=self.capture_mode,
                                        capture_display=self.capture_display,
                                    )
                                    latest_sent_frame["frame"] = fresh
                                    await ws.send(MEDIA_HEADER.pack(1, time.monotonic() - t0, seq) + fresh.jpeg_bytes)
                                    await ws.send(json.dumps({
                                        "type": "media.frame.result",
                                        "data": {"request_id": req_id, "ok": True, "seq": seq},
                                    }))
                                except Exception:
                                    await ws.send(json.dumps({
                                        "type": "media.frame.result",
                                        "data": {"request_id": req_id, "ok": False},
                                    }))
                            elif etype == "computer.commands":
                                results = []
                                for item in d.get("cmds") or []:
                                    cid = item.get("cmd_id", "")
                                    line = str(item.get("line", ""))
                                    # Wire lines from SkydiveAppSession are translated into frame pixels
                                    wire_norm = line.strip()
                                    if wire_norm.startswith("double "):
                                        wire_norm = "double_click " + wire_norm[7:]
                                    elif wire_norm.startswith("click ") and wire_norm.endswith(" right"):
                                        wire_norm = "right_click " + wire_norm[6:-6].strip()
                                    parsed = parse_action_line(wire_norm)
                                    ok, err = True, None
                                    t_exec0 = time.perf_counter()
                                    if parsed is not None:
                                        tgt = item.get("target")
                                        f_ref = latest_sent_frame["frame"]
                                        if tgt and f_ref and f_ref.width > 0:
                                            bx, by, bw, bh = getattr(f_ref, "bounds", None) or (0, 0, self.screen_w, self.screen_h)
                                            rx = int(bx + float(tgt.get("x", 0)) / f_ref.width * bw)
                                            ry = int(by + float(tgt.get("y", 0)) / f_ref.height * bh)
                                            self.ui_queue.put(("cursor", (rx, ry, parsed.verb)))
                                            if parsed.verb in ("click", "double_click", "right_click", "drag"):
                                                self.ui_queue.put(("ripple", (rx, ry)))
                                        res = await self.executor.execute(parsed, latest_sent_frame["frame"])
                                        ok, err = res.ok, res.error
                                        if not ok and err and "Windows UIPI" in str(err):
                                            self.ui_queue.put(("say", "⚠ 目标窗口为管理员权限（Windows UIPI 拦截），请人工接管或在 ⚙ 设置中点击「Restart as Admin」。"))
                                    exec_ms = round((time.perf_counter() - t_exec0) * 1000.0, 1)
                                    results.append({"cmd_id": cid, "ok": ok, "error": err, "exec_ms": exec_ms, "at": time.time()})
                                await ws.send(json.dumps({"type": "computer.command.results", "data": {"results": results}}))
                    finally:
                        self.out_queue = None
                        for t in tasks:
                            t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                if err != last_net_error:
                    last_net_error = err
                    print(f"[WIN-NET] connection lost: {err}", flush=True)
            finally:
                self.out_queue = None
            if not self.stop_flag.is_set():
                self.ui_queue.put(("status", "Reconnecting"))
                await asyncio.sleep(1.5)

    def run(self) -> None:
        net_thread = threading.Thread(target=lambda: asyncio.run(self._network_main()), daemon=True)
        net_thread.start()
        self.root.after(40, self._ui_tick)
        self.root.mainloop()
        self.stop_flag.set()


class _HeadlessTkStub:
    """Minimal UI stub used when a minimal Python distribution lacks `_tkinter` (falls back to Edge/Browser `--app` UI)."""

    class _Widget:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._text = str(_kw.get("text", ""))
            self.config_kwargs: dict[str, Any] = dict(_kw)

        def pack(self, *_a: Any, **_kw: Any) -> None: pass
        def pack_forget(self) -> None: pass
        def bind(self, *_a: Any, **_kw: Any) -> None: pass
        def configure(self, **_kw: Any) -> None:
            self.config_kwargs.update(_kw)
            if "text" in _kw:
                self._text = str(_kw["text"])
        def title(self, *_a: Any) -> None: pass
        def overrideredirect(self, *_a: Any) -> None: pass
        def attributes(self, *_a: Any) -> None: pass
        def wm_attributes(self, *_a: Any) -> None: pass
        def geometry(self, *_a: Any) -> None: pass
        def update_idletasks(self) -> None: pass
        def winfo_id(self) -> int: return 0
        def winfo_x(self) -> int: return 0
        def winfo_y(self) -> int: return 0
        def insert(self, *_a: Any) -> None: pass
        def get(self) -> str: return self._text
        def delete(self, *_a: Any) -> None: self._text = ""
        def create_text(self, *_a: Any, **_kw: Any) -> int: return 1
        def create_rectangle(self, *_a: Any, **_kw: Any) -> int: return 2
        def create_line(self, *_a: Any, **_kw: Any) -> int: return 3
        def create_oval(self, *_a: Any, **_kw: Any) -> int: return 4
        def bbox(self, *_a: Any) -> tuple[int, int, int, int]: return (0, 0, 100, 24)
        def tag_lower(self, *_a: Any) -> None: pass

    class StringVar:
        def __init__(self, value: str = "") -> None: self._v = value
        def get(self) -> str: return self._v
        def set(self, v: str) -> None: self._v = v

    class Tk(_Widget):
        def __init__(self) -> None:
            super().__init__()
            self._stopped = False

        def after(self, ms: int, fn: Any) -> None:
            if not self._stopped:
                t = threading.Timer(ms / 1000.0, fn)
                t.daemon = True
                t.start()

        def mainloop(self) -> None:
            while not self._stopped:
                time.sleep(0.2)

        def destroy(self) -> None:
            self._stopped = True

    Toplevel = Frame = Label = Entry = Button = Radiobutton = Canvas = _Widget


def _load_tk_or_fallback(http_console_url: str) -> Any:
    try:
        import tkinter as tk

        return tk, False
    except Exception as exc:
        print(f"[WIN-UI] tkinter unavailable ({exc}); opening Web Console at {http_console_url}", flush=True)
        try:
            webbrowser.open(http_console_url)
        except Exception:
            pass
        return _HeadlessTkStub, True


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    ap = argparse.ArgumentParser(description="鱼control Native Windows Companion")
    ap.add_argument("--url", default="ws://127.0.0.1:8790/v1/session")
    ap.add_argument("--max-edge", type=int, default=1280)
    ap.add_argument("--owns-backend", action="store_true", help="Shut down launcher-spawned local backend on Quit if no other sessions are active")
    args = ap.parse_args()
    http_console = args.url.replace("wss://", "https://").replace("ws://", "http://").split("/v1/")[0] + "/console"
    tk_mod, _ = _load_tk_or_fallback(http_console)
    MiniSkydiveWindowsClient(
        args.url,
        max_edge=args.max_edge,
        tk_module=tk_mod,
        owns_backend=bool(args.owns_backend),
    ).run()


if __name__ == "__main__":
    main()
