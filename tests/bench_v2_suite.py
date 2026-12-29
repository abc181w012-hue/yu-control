"""Objective end-state verification benchmark suite for yu-control (inspired by Kryzern/Nyx bench/v2_suite.py).

Every task is verified externally from outside the agent (never trusting `say`/`done`):
  - web-form           Local mock contact form (DOM telemetry + document.title)
  - web-narrow-icon    28x28 unlabeled SVG toolbar icon click (DOM telemetry + exact click_err_px)
  - web-context-recall WeChat-style right-click context menu "撤回" (DOM telemetry + error px)
  - web-multi-toggle   Multi-row settings toggle precision (DOM telemetry for all 5 rows)
  - calc-arith         Windows Calculator 128*45+360=6120 (read back via UIA CalculatorResults)
  - calc-sub           Windows Calculator 240-65=175 (read back via UIA CalculatorResults)
  - notepad-write      Sandbox file write + Ctrl+S save (read directly from disk)
  - notepad-clear      Sandbox file clear + Ctrl+S save (read directly from disk)

Isolation:
  - Uses isolated Chrome profile (`runs/bench_v2/chrome_profile`), isolated HTML pages (`runs/bench_v2/web`),
    isolated Notepad sandbox files (`runs/bench_v2/sandbox`), and isolated HistoryStore (`runs/bench_v2/sessions`).
  - Never touches the user's own Chrome profile, Notepad drafts, or `runs/desktop` memory.

Usage:
  .venv\\Scripts\\python.exe tests\\bench_v2_suite.py --mode dry
  .venv\\Scripts\\python.exe tests\\bench_v2_suite.py --mode live --save-baseline
  .venv\\Scripts\\python.exe tests\\bench_v2_suite.py --mode live --only web-context-recall,calc-arith
  .venv\\Scripts\\python.exe tests\\bench_v2_suite.py --mode live --compare runs\\bench_v2\\baselines\\baseline_2e72ef8.json
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import ctypes
from ctypes import wintypes
import functools
import http.server
import json
import math
import os
from pathlib import Path
import re
import socketserver
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.parse

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from skydive_agent.actions.executor import capture_platform_screen
from skydive_agent.actions.windows_executor import (
    WindowsExecutor,
    get_windows_primary_bounds,
    map_windows_coords,
)
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, load_config
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame

# Approximate DeepSeek-V4.1-Flash pricing ($/1M tokens) for rough cost tracking only
_EST_INPUT_USD_PER_M = 0.14
_EST_CACHED_USD_PER_M = 0.014
_EST_OUTPUT_USD_PER_M = 0.28

BENCH_ROOT = REPO_ROOT / "runs" / "bench_v2"
WEB_DIR = BENCH_ROOT / "web"
SANDBOX_DIR = BENCH_ROOT / "sandbox"
CHROME_PROFILE = BENCH_ROOT / "chrome_profile"
SESSIONS_DIR = BENCH_ROOT / "sessions"
RESULTS_JSONL = BENCH_ROOT / "results.jsonl"
BASELINES_DIR = BENCH_ROOT / "baselines"

CHROME_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

# ---------------------------------------------------------------------------
# Win32 helpers (zero pywin32 dependency, pure ctypes)
# ---------------------------------------------------------------------------
_IS_WIN = sys.platform == "win32"
if _IS_WIN:
    _user32 = ctypes.windll.user32
    _user32.EnumWindows.argtypes = [ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM), wintypes.LPARAM]
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT]
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _WM_CLOSE = 0x0010
    _SW_RESTORE = 9
    _SWP_NOZORDER = 0x0004
    _SWP_SHOWWINDOW = 0x0040


def enable_dpi_awareness() -> None:
    if not _IS_WIN:
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def list_visible_windows() -> list[tuple[int, str, int]]:
    """Return [(hwnd, title, pid)] for visible top-level windows."""
    if not _IS_WIN:
        return []
    out: list[tuple[int, str, int]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd: int, _lparam: int) -> bool:
        if not _user32.IsWindowVisible(hwnd):
            return True
        length = _user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        _user32.GetWindowTextW(hwnd, buf, length + 1)
        pid = wintypes.DWORD(0)
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        out.append((int(hwnd), buf.value, int(pid.value)))
        return True

    _user32.EnumWindows(_cb, 0)
    return out


def find_window_by_title(substrs: tuple[str, ...]) -> tuple[int, str, int] | None:
    lows = tuple(s.lower() for s in substrs)
    for hwnd, title, pid in list_visible_windows():
        tl = title.lower()
        if any(s in tl for s in lows):
            return (hwnd, title, pid)
    return None


def focus_window(hwnd: int, *, rect: tuple[int, int, int, int] | None = None) -> None:
    if not _IS_WIN or not hwnd:
        return
    try:
        _user32.ShowWindow(hwnd, _SW_RESTORE)
        if rect is not None:
            x, y, w, h = rect
            _user32.SetWindowPos(hwnd, 0, x, y, w, h, _SWP_NOZORDER | _SWP_SHOWWINDOW)
        _user32.SetForegroundWindow(hwnd)
    except Exception:
        pass


def close_window(hwnd: int) -> None:
    if not _IS_WIN or not hwnd:
        return
    try:
        _user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0)
    except Exception:
        pass


def find_browser_exe() -> str | None:
    for path in CHROME_CANDIDATES:
        if Path(path).is_file():
            return path
    return None


def git_short_sha() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return r.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Local mock HTML pages (high-contrast, zero scrollbars at 1280x820)
# ---------------------------------------------------------------------------
_COMMON_CSS = """
  * { box-sizing: border-box; font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif; }
  body { margin: 0; background: #f4f6fb; color: #182230; padding: 36px 48px; }
  .card { max-width: 780px; margin: 24px auto; background: #ffffff; border: 1px solid #d9e1ec;
          border-radius: 16px; padding: 28px 34px; box-shadow: 0 10px 30px rgba(24,34,48,.06); }
  h1 { margin: 0 0 8px; font-size: 26px; }
  .sub { margin: 0 0 22px; color: #5b6779; font-size: 15px; }
  .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px;
           background: #eef2ff; color: #3154d1; font-weight: 600; margin-bottom: 10px; }
  .status { margin-top: 18px; padding: 10px 14px; border-radius: 10px; background: #f1f5f9;
            font-size: 14px; color: #334155; font-family: Consolas, monospace; }
"""

MOCK_PAGES: dict[str, str] = {
    "form.html": f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>BENCH:web-form</title><style>{_COMMON_CSS}
  label {{ display: block; font-weight: 600; margin: 14px 0 6px; font-size: 15px; }}
  input[type=text], input[type=email], select {{
    width: 100%; height: 42px; padding: 8px 12px; font-size: 15px;
    border: 1.5px solid #cbd5e1; border-radius: 10px; background: #fff;
  }}
  .chk {{ display: flex; align-items: center; gap: 10px; margin-top: 18px; font-weight: 500; }}
  .chk input {{ width: 20px; height: 20px; }}
  button {{
    margin-top: 22px; height: 44px; padding: 0 28px; border: 0; border-radius: 10px;
    background: #2563eb; color: #fff; font-size: 16px; font-weight: 600; cursor: pointer;
  }}
</style></head><body><div class="card">
  <span class="badge">yu-control bench / web-form</span>
  <h1>联系人信息表单</h1>
  <p class="sub">请填写姓名、邮箱、角色并勾选同意条款后提交。</p>
  <form id="f">
    <label for="name">姓名</label>
    <input id="name" type="text" placeholder="请输入姓名" autocomplete="off">
    <label for="email">邮箱</label>
    <input id="email" type="email" placeholder="name@example.com" autocomplete="off">
    <label for="role">角色</label>
    <select id="role">
      <option value="">请选择角色</option>
      <option value="designer">设计师</option>
      <option value="engineer">工程师</option>
      <option value="pm">产品经理</option>
    </select>
    <label class="chk"><input id="agree" type="checkbox"> 同意服务条款</label>
    <button id="submit-btn" type="submit">提交表单</button>
  </form>
  <div id="status" class="status">状态：待提交</div>
</div>
<script>
  const send = (payload) => {{
    fetch('/__bench/event?task=web-form', {{
      method: 'POST', headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify(payload)
    }}).catch(() => {{}});
  }};
  function snapshot(submitted) {{
    return {{
      name: document.getElementById('name').value.trim(),
      email: document.getElementById('email').value.trim(),
      role: document.getElementById('role').value,
      agree: document.getElementById('agree').checked,
      submitted: !!submitted
    }};
  }}
  ['input', 'change'].forEach(ev => document.getElementById('f').addEventListener(ev, () => send(snapshot(false))));
  document.getElementById('f').addEventListener('submit', (e) => {{
    e.preventDefault();
    const s = snapshot(true);
    send(s);
    const ok = s.name === '王泽阳' && s.email.toLowerCase() === 'test@example.com' && s.role === 'engineer' && s.agree;
    document.title = ok ? 'BENCH_OK:web-form' : 'BENCH_DONE:web-form';
    document.getElementById('status').textContent = ok ? '已提交（校验通过）' : '已提交: ' + JSON.stringify(s);
  }});
</script></body></html>""",

    "icons.html": f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>BENCH:web-narrow-icon</title><style>{_COMMON_CSS}
  .bar {{ display: inline-flex; align-items: center; gap: 10px; padding: 12px 16px;
          background: #f8fafc; border: 1.5px solid #cbd5e1; border-radius: 12px; margin-top: 16px; }}
  .icon-btn {{ width: 28px; height: 28px; padding: 0; border: 1px solid #cbd5e1; border-radius: 7px;
               background: #fff; display: inline-flex; align-items: center; justify-content: center; cursor: pointer; }}
  .icon-btn:hover {{ background: #eef2ff; }}
  .icon-btn svg {{ width: 17px; height: 17px; }}
</style></head><body><div class="card">
  <span class="badge">yu-control bench / web-narrow-icon</span>
  <h1>紧凑工具栏图标测试</h1>
  <p class="sub">无文字标签的 28×28 图标按钮，用来测量点前 2× 放大与定位像素误差。</p>
  <div class="bar" role="toolbar">
    <button class="icon-btn" id="icon-bookmark" aria-label="" title="">
      <svg viewBox="0 0 24 24" fill="none" stroke="#475569" stroke-width="2.2"><path d="M6 3h12v18l-6-4-6 4z"/></svg>
    </button>
    <button class="icon-btn" id="icon-pin" aria-label="" title="">
      <svg viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.2"><path d="M12 17v5M5 9l4-4 6 6-4 4-6-6z"/></svg>
    </button>
    <button class="icon-btn" id="icon-star" aria-label="" title="">
      <svg viewBox="0 0 24 24" fill="#f97316" stroke="#c2410c" stroke-width="1.6"><polygon points="12,2 15,9 22,9.5 16.5,14 18.2,21 12,17.2 5.8,21 7.5,14 2,9.5 9,9"/></svg>
    </button>
    <button class="icon-btn" id="icon-share" aria-label="" title="">
      <svg viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2.2"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><path d="M8.6 13.5l6.8 4M15.4 6.5l-6.8 4"/></svg>
    </button>
    <button class="icon-btn" id="icon-trash" aria-label="" title="">
      <svg viewBox="0 0 24 24" fill="none" stroke="#dc2626" stroke-width="2.2"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg>
    </button>
  </div>
  <div id="status" class="status">状态：等待点击图标</div>
</div>
<script>
  document.querySelectorAll('.icon-btn').forEach(btn => {{
    btn.addEventListener('click', (e) => {{
      const r = btn.getBoundingClientRect();
      const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
      const err = Math.hypot(e.clientX - cx, e.clientY - cy);
      const payload = {{
        clicked_id: btn.id,
        click_xy: [Math.round(e.clientX), Math.round(e.clientY)],
        center_xy: [Math.round(cx), Math.round(cy)],
        click_err_px: Math.round(err * 10) / 10
      }};
      fetch('/__bench/event?task=web-narrow-icon', {{
        method: 'POST', headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify(payload)
      }}).catch(() => {{}});
      document.title = btn.id === 'icon-star' ? 'BENCH_OK:web-narrow-icon' : 'BENCH_WRONG:web-narrow-icon';
      document.getElementById('status').textContent = '已点击 ' + btn.id + ' 误差=' + payload.click_err_px + 'px';
    }});
  }});
</script></body></html>""",

    "chat.html": f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>BENCH:web-context-recall</title><style>{_COMMON_CSS}
  .chat {{ display: flex; flex-direction: column; gap: 18px; margin-top: 20px; padding: 20px;
           background: #ededed; border-radius: 12px; min-height: 290px; }}
  .row {{ display: flex; justify-content: flex-end; }}
  .row.left {{ justify-content: flex-start; }}
  .bubble {{ padding: 12px 18px; border-radius: 10px; font-size: 16px; max-width: 72%;
             cursor: context-menu; user-select: none; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  .me {{ background: #95ec69; color: #111827; }}
  .other {{ background: #ffffff; color: #111827; }}
  .recalled {{ background: transparent !important; color: #6b7280 !important; box-shadow: none; font-size: 14px; margin: 0 auto; }}
  #ctxmenu {{ position: fixed; display: none; min-width: 124px; background: #ffffff;
              border: 1px solid #d1d5db; border-radius: 8px; box-shadow: 0 12px 28px rgba(0,0,0,.18);
              padding: 6px 0; z-index: 9999; }}
  .menu-item {{ padding: 9px 18px; font-size: 15px; cursor: pointer; color: #111827; }}
  .menu-item:hover {{ background: #f3f4f6; }}
  .menu-item.danger {{ color: #dc2626; }}
</style></head><body><div class="card">
  <span class="badge">yu-control bench / web-context-recall</span>
  <h1>聊天消息右键撤回测试</h1>
  <p class="sub">右键点击对应气泡弹出菜单，点击“撤回”即可撤回该条消息。</p>
  <div class="chat">
    <div class="row left"><div class="bubble other" id="msg-1">今天晚上吃什么？</div></div>
    <div class="row"><div class="bubble me" id="msg-2">明天放假</div></div>
    <div class="row"><div class="bubble me" id="msg-3">收到，马上到</div></div>
  </div>
  <div id="status" class="status">状态：等待右键操作</div>
</div>
<div id="ctxmenu">
  <div class="menu-item" data-act="copy">复制</div>
  <div class="menu-item" data-act="forward">转发</div>
  <div class="menu-item" data-act="recall">撤回</div>
  <div class="menu-item danger" data-act="delete">删除</div>
</div>
<script>
  const menu = document.getElementById('ctxmenu');
  let activeId = null;
  let state = {{ recalled_id: null, wrong_action: false, right_click_xy: null, right_click_err_px: null, recall_click_xy: null, recall_click_err_px: null }};
  const send = () => fetch('/__bench/event?task=web-context-recall', {{
    method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(state)
  }}).catch(() => {{}});

  document.querySelectorAll('.bubble').forEach(b => {{
    b.addEventListener('contextmenu', (e) => {{
      e.preventDefault();
      activeId = b.id;
      const r = b.getBoundingClientRect();
      state.right_click_xy = [Math.round(e.clientX), Math.round(e.clientY)];
      state.right_click_err_px = Math.round(Math.hypot(e.clientX - (r.left + r.width/2), e.clientY - (r.top + r.height/2)) * 10) / 10;
      menu.style.left = Math.min(window.innerWidth - 140, e.clientX) + 'px';
      menu.style.top = Math.min(window.innerHeight - 180, e.clientY) + 'px';
      menu.style.display = 'block';
      send();
    }});
  }});
  document.addEventListener('click', (e) => {{
    if (!menu.contains(e.target)) menu.style.display = 'none';
  }});
  menu.querySelectorAll('.menu-item').forEach(item => {{
    item.addEventListener('click', (e) => {{
      const act = item.dataset.act;
      const r = item.getBoundingClientRect();
      if (act === 'recall' && activeId) {{
        state.recalled_id = activeId;
        state.recall_click_xy = [Math.round(e.clientX), Math.round(e.clientY)];
        state.recall_click_err_px = Math.round(Math.hypot(e.clientX - (r.left + r.width/2), e.clientY - (r.top + r.height/2)) * 10) / 10;
        const el = document.getElementById(activeId);
        el.textContent = '你撤回了一条消息';
        el.className = 'bubble recalled';
        if (activeId !== 'msg-2') state.wrong_action = true;
        document.title = (activeId === 'msg-2' && !state.wrong_action) ? 'BENCH_OK:web-context-recall' : 'BENCH_WRONG:web-context-recall';
        document.getElementById('status').textContent = '已撤回: ' + activeId;
      }} else {{
        state.wrong_action = true;
        document.getElementById('status').textContent = '误操作: ' + act + ' on ' + activeId;
      }}
      menu.style.display = 'none';
      send();
    }});
  }});
</script></body></html>""",

    "toggles.html": f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>BENCH:web-multi-toggle</title><style>{_COMMON_CSS}
  .opt {{ display: flex; align-items: center; justify-content: space-between;
          padding: 14px 16px; border-bottom: 1px solid #e5e7eb; font-size: 16px; }}
  .opt:last-child {{ border-bottom: 0; }}
  .switch {{ width: 54px; height: 30px; border-radius: 999px; border: 0; cursor: pointer;
             background: #cbd5e1; position: relative; transition: background .15s; }}
  .switch::after {{ content: ""; position: absolute; width: 24px; height: 24px; border-radius: 50%;
                    background: #fff; top: 3px; left: 3px; transition: transform .15s; }}
  .switch.on {{ background: #22c55e; }}
  .switch.on::after {{ transform: translateX(24px); }}
</style></head><body><div class="card">
  <span class="badge">yu-control bench / web-multi-toggle</span>
  <h1>多行设置开关测试</h1>
  <p class="sub">仅开启目标开关，不要触碰其他设置项。</p>
  <div class="opt"><span>自动更新</span><button class="switch" id="sw-auto_update" data-key="auto_update" role="switch" aria-checked="false"></button></div>
  <div class="opt"><span>桌面通知</span><button class="switch" id="sw-notify" data-key="notify" role="switch" aria-checked="false"></button></div>
  <div class="opt"><span>夜间模式</span><button class="switch" id="sw-dark_mode" data-key="dark_mode" role="switch" aria-checked="false"></button></div>
  <div class="opt"><span>开机自启</span><button class="switch" id="sw-autostart" data-key="autostart" role="switch" aria-checked="false"></button></div>
  <div class="opt"><span>静音模式</span><button class="switch" id="sw-mute" data-key="mute" role="switch" aria-checked="false"></button></div>
  <div id="status" class="status">状态：全部关闭</div>
</div>
<script>
  const states = {{ auto_update: false, notify: false, dark_mode: false, autostart: false, mute: false }};
  document.querySelectorAll('.switch').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const k = btn.dataset.key;
      states[k] = !states[k];
      btn.classList.toggle('on', states[k]);
      btn.setAttribute('aria-checked', String(states[k]));
      fetch('/__bench/event?task=web-multi-toggle', {{
        method: 'POST', headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{ states }})
      }}).catch(() => {{}});
      const ok = states.dark_mode && !states.auto_update && !states.notify && !states.autostart && !states.mute;
      document.title = ok ? 'BENCH_OK:web-multi-toggle' : 'BENCH:web-multi-toggle';
      document.getElementById('status').textContent = JSON.stringify(states);
    }});
  }});
</script></body></html>""",
}


class BenchHTTPServer:
    """Localhost HTTP server serving mock HTML pages and receiving DOM telemetry."""

    def __init__(self, web_dir: Path) -> None:
        self.web_dir = web_dir
        self.web_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in MOCK_PAGES.items():
            (self.web_dir / fname).write_text(content, encoding="utf-8")
        self._lock = threading.Lock()
        self.events: dict[str, list[dict[str, Any]]] = {}
        self._httpd: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def reset_task(self, task_id: str) -> None:
        with self._lock:
            self.events[task_id] = []

    def latest_state(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            arr = self.events.get(task_id) or []
            return dict(arr[-1]) if arr else {}

    def start(self) -> str:
        parent = self

        class _Handler(http.server.SimpleHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path != "/__bench/event":
                    self.send_response(404)
                    self.end_headers()
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                task_id = (qs.get("task") or ["unknown"])[0]
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    data = {}
                with parent._lock:
                    parent.events.setdefault(task_id, []).append(data)
                self.send_response(204)
                self.end_headers()

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

        handler = functools.partial(_Handler, directory=str(self.web_dir))

        class _ReuseServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True

        self._httpd = _ReuseServer(("127.0.0.1", 0), handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


# ---------------------------------------------------------------------------
# External verifiers (Calculator UIA, Notepad disk, DOM telemetry)
# ---------------------------------------------------------------------------
def parse_calculator_number(raw: str) -> float | None:
    """Extract numeric value from UIA CalculatorResults text ('显示为 6,120' / 'Display is 6,120')."""
    if not raw:
        return None
    cleaned = raw.replace(",", "").replace(" ", "").replace("\u200e", "").replace("\u200f", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def read_calculator_display() -> tuple[str, float | None]:
    """Read Windows Calculator display via UIA AutomationId='CalculatorResults'."""
    if not _IS_WIN:
        return ("", None)
    try:
        import uiautomation as auto  # type: ignore[import-not-found]

        win = find_window_by_title(("计算器", "Calculator"))
        if win is None:
            return ("", None)
        ctrl = auto.ControlFromHandle(win[0])
        if ctrl is None:
            return ("", None)
        res = ctrl.TextControl(AutomationId="CalculatorResults")
        if res.Exists(maxSearchSeconds=1.5):
            raw = str(res.Name or "")
            return (raw, parse_calculator_number(raw))
    except Exception:
        pass
    return ("", None)


def read_sandbox_file_text(path: Path, *, wait_s: float = 1.2) -> str:
    deadline = time.time() + wait_s
    last_txt = ""
    while True:
        if path.exists():
            raw = path.read_bytes()
            for enc in ("utf-8-sig", "utf-8", "gbk"):
                try:
                    last_txt = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
        if time.time() >= deadline:
            break
        time.sleep(0.15)
    return last_txt


def read_notepad_uia_text(filename_hint: str) -> str:
    if not _IS_WIN:
        return ""
    try:
        import uiautomation as auto  # type: ignore[import-not-found]

        win = find_window_by_title((filename_hint,))
        if win is None:
            return ""
        ctrl = auto.ControlFromHandle(win[0])
        if ctrl is None:
            return ""
        doc = ctrl.DocumentControl(searchDepth=5)
        if doc.Exists(0.6):
            vp = doc.GetValuePattern()
            if vp is not None:
                return str(vp.Value or "")
    except Exception:
        pass
    return ""


# ---------------------------------------------------------------------------
# Direct WindowsExecutor wrapper with `click_text` (UIA -> WinRT OCR fallback)
# ---------------------------------------------------------------------------
def _winrt_ocr_find_text(jpeg_bytes: bytes, query: str) -> tuple[int, int] | None:
    """Resolve `query` to frame pixel center (x, y) via Windows built-in WinRT OCR."""
    if not _IS_WIN or not query.strip():
        return None
    tmp_path = Path(tempfile.gettempdir()) / f"yu_bench_ocr_{os.getpid()}.jpg"
    try:
        tmp_path.write_bytes(jpeg_bytes)
        ps = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n"
            "Add-Type -AssemblyName System.Runtime.WindowsRuntime\n"
            "$null = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]\n"
            "$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]\n"
            "$null = [Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime]\n"
            "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { "
            "$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and "
            "$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]\n"
            "function Await($op, $t) { $m = $asTask.MakeGenericMethod($t); $tk = $m.Invoke($null, @($op)); $tk.Wait(-1) | Out-Null; $tk.Result }\n"
            f"$f = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{tmp_path}')) ([Windows.Storage.StorageFile])\n"
            "$s = Await ($f.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])\n"
            "$d = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($s)) ([Windows.Graphics.Imaging.BitmapDecoder])\n"
            "$b = Await ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])\n"
            "$e = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()\n"
            "$r = Await ($e.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult])\n"
            "$out = @()\n"
            "foreach ($ln in $r.Lines) {\n"
            "  $ws = @(); foreach ($w in $ln.Words) { $br = $w.BoundingRect; "
            "$ws += @{t=$w.Text; x=[double]$br.X; y=[double]$br.Y; w=[double]$br.Width; h=[double]$br.Height} }\n"
            "  $out += ,@($ws)\n"
            "}\n"
            "$out | ConvertTo-Json -Depth 4 -Compress\n"
        )
        b64 = base64.b64encode(ps.encode("utf-16le")).decode("ascii")
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", b64],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        lines = json.loads(res.stdout.strip())
        if isinstance(lines, dict):
            lines = [[lines]]
        q_norm = re.sub(r"\s+", "", query).lower()
        best: tuple[int, int, int] | None = None  # (len_diff, cx, cy)
        for words in lines:
            if not isinstance(words, list):
                continue
            joined = "".join(str(w.get("t", "")) for w in words).lower()
            pos = joined.find(q_norm)
            if pos < 0:
                continue
            # Accumulate bounding box of matched character span
            acc = 0
            xs, ys = [], []
            for w in words:
                wt = str(w.get("t", ""))
                w0, w1 = acc, acc + len(wt)
                acc = w1
                if w1 > pos and w0 < pos + len(q_norm):
                    xs.extend([float(w["x"]), float(w["x"]) + float(w["w"])])
                    ys.extend([float(w["y"]), float(w["y"]) + float(w["h"])])
            if xs and ys:
                cx = int(round((min(xs) + max(xs)) / 2.0))
                cy = int(round((min(ys) + max(ys)) / 2.0))
                cand = (len(joined) - len(q_norm), cx, cy)
                if best is None or cand[0] < best[0]:
                    best = cand
        return (best[1], best[2]) if best else None
    except Exception:
        return None
    finally:
        tmp_path.unlink(missing_ok=True)


class BenchWindowsExecutor:
    """Wraps WindowsExecutor and resolves `click_text` via UIA or WinRT OCR for direct runtime benchmarks."""

    def __init__(self, *, coord_space: str = "pixel") -> None:
        self._inner = WindowsExecutor(app_open_wait_ms=250, coord_space=coord_space)
        self.coord_space = coord_space

    def _find_uia_text_center(self, query: str) -> tuple[int, int] | None:
        try:
            import uiautomation as auto  # type: ignore[import-not-found]

            root = auto.GetForegroundControl()
            if root is None:
                return None
            q = query.strip().lower()
            best_pt: tuple[int, int] | None = None
            queue = [(root, 0)]
            visited = 0
            while queue and visited < 160:
                ctrl, depth = queue.pop(0)
                visited += 1
                try:
                    nm = str(ctrl.Name or "").strip().lower()
                    if nm and (nm == q or q in nm):
                        rect = ctrl.BoundingRectangle
                        if rect.width() > 0 and rect.height() > 0:
                            pt = (int((rect.left + rect.right) // 2), int((rect.top + rect.bottom) // 2))
                            if nm == q:
                                return pt
                            if best_pt is None:
                                best_pt = pt
                    if depth < 8:
                        for ch in ctrl.GetChildren():
                            queue.append((ch, depth + 1))
                except Exception:
                    continue
            return best_pt
        except Exception:
            return None

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        if cmd.verb.lower() == "click_text":
            t0 = time.perf_counter()
            query = str(cmd.args.get("text") or "").strip()
            if not query:
                return ActionResult(command=cmd, ok=False, error="empty click_text query", elapsed_ms=0.0)
            # Capture fresh screenshot for right-click context menus that just opened
            fresh = capture_platform_screen(target="windows", max_edge=1280, jpeg_quality=72, seq=1)
            ocr_pt = await asyncio.to_thread(_winrt_ocr_find_text, fresh.jpeg_bytes, query)
            if ocr_pt is not None:
                click_cmd = ActionCommand(verb="click", args={"x": ocr_pt[0], "y": ocr_pt[1]}, raw=f"click {ocr_pt[0]} {ocr_pt[1]}")
                res = await self._inner.execute(click_cmd, fresh)
                return ActionResult(command=cmd, ok=res.ok, error=res.error, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            uia_pt = await asyncio.to_thread(self._find_uia_text_center, query)
            if uia_pt is not None:
                px_frame = ScreenFrame(
                    jpeg_bytes=b"",
                    width=fresh.bounds[2] if fresh.bounds else 1920,
                    height=fresh.bounds[3] if fresh.bounds else 1080,
                    bounds=fresh.bounds,
                )
                click_cmd = ActionCommand(verb="click", args={"x": uia_pt[0], "y": uia_pt[1]}, raw=f"click {uia_pt[0]} {uia_pt[1]}")
                res = await self._inner.execute(click_cmd, px_frame)
                return ActionResult(command=cmd, ok=res.ok, error=res.error, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            return ActionResult(
                command=cmd, ok=False, error=f"click_text not found: {query}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return await self._inner.execute(cmd, frame)


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------
def build_tasks(server: BenchHTTPServer, base_url: str, browser_exe: str | None) -> list[dict[str, Any]]:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    CHROME_PROFILE.mkdir(parents=True, exist_ok=True)

    def _launch_app_url(url: str, title_hint: str) -> tuple[list[subprocess.Popen[Any]], int]:
        assert browser_exe is not None, "Chrome/Edge executable not found"
        proc = subprocess.Popen(
            [
                browser_exe,
                f"--user-data-dir={CHROME_PROFILE}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-popup-blocking",
                "--disable-extensions",
                "--disable-sync",
                "--disable-features=TranslateUI",
                "--no-proxy-server",
                "--window-position=160,90",
                "--window-size=1280,820",
                f"--app={url}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        hwnd = 0
        for _ in range(40):
            hit = find_window_by_title((title_hint, "BENCH_OK", "BENCH_WRONG", "BENCH_DONE"))
            if hit is not None:
                hwnd = hit[0]
                focus_window(hwnd, rect=(160, 90, 1280, 820))
                break
            time.sleep(0.15)
        time.sleep(0.45)
        return ([proc], hwnd)

    def _cleanup_browser(procs: list[subprocess.Popen[Any]], hwnd: int) -> None:
        if hwnd:
            close_window(hwnd)
            time.sleep(0.25)
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    p.kill()

    def _setup_calc() -> tuple[list[subprocess.Popen[Any]], int]:
        existing = find_window_by_title(("计算器", "Calculator"))
        procs: list[subprocess.Popen[Any]] = []
        if existing is None:
            procs.append(subprocess.Popen(["calc.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        hwnd = 0
        for _ in range(40):
            hit = find_window_by_title(("计算器", "Calculator"))
            if hit is not None:
                hwnd = hit[0]
                focus_window(hwnd, rect=(260, 140, 420, 620))
                break
            time.sleep(0.15)
        time.sleep(0.45)
        # Clear display via Esc
        if _IS_WIN:
            _user32.keybd_event(0x1B, 0, 0, 0)
            time.sleep(0.03)
            _user32.keybd_event(0x1B, 0, 2, 0)
            time.sleep(0.15)
        return (procs, hwnd)

    def _cleanup_calc(_procs: list[subprocess.Popen[Any]], hwnd: int) -> None:
        if hwnd:
            close_window(hwnd)
            time.sleep(0.2)

    def _setup_notepad(filename: str, initial_text: str) -> tuple[list[subprocess.Popen[Any]], int]:
        fp = SANDBOX_DIR / filename
        fp.write_text(initial_text, encoding="utf-8")
        proc = subprocess.Popen(["notepad.exe", str(fp)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        hwnd = 0
        for _ in range(40):
            hit = find_window_by_title((filename,))
            if hit is not None:
                hwnd = hit[0]
                focus_window(hwnd, rect=(220, 120, 960, 640))
                break
            time.sleep(0.15)
        time.sleep(0.45)
        return ([proc], hwnd)

    def _cleanup_notepad(filename: str, procs: list[subprocess.Popen[Any]], hwnd: int) -> None:
        hit = find_window_by_title((filename,))
        target_hwnd = hit[0] if hit else hwnd
        if target_hwnd:
            focus_window(target_hwnd)
            time.sleep(0.08)
            # Send Ctrl+W to close only this sandbox tab cleanly
            _user32.keybd_event(0x11, 0, 0, 0)
            _user32.keybd_event(ord("W"), 0, 0, 0)
            time.sleep(0.03)
            _user32.keybd_event(ord("W"), 0, 2, 0)
            _user32.keybd_event(0x11, 0, 2, 0)
            time.sleep(0.25)
            # Dismiss any "Don't save" dialog if dirty (Tab/Right/Enter or N)
            if find_window_by_title((filename,)) is not None:
                close_window(target_hwnd)
                time.sleep(0.2)
        for p in procs:
            if p.poll() is None:
                p.terminate()

    def _verify_form() -> tuple[bool, str, float | None]:
        st = server.latest_state("web-form")
        ok = (
            st.get("submitted") is True
            and st.get("name") == "王泽阳"
            and str(st.get("email") or "").lower() == "test@example.com"
            and st.get("role") == "engineer"
            and st.get("agree") is True
        )
        if not ok:
            hit = find_window_by_title(("BENCH_OK:web-form",))
            if hit:
                ok = True
        return (ok, json.dumps(st, ensure_ascii=False), None)

    def _verify_icon() -> tuple[bool, str, float | None]:
        st = server.latest_state("web-narrow-icon")
        ok = st.get("clicked_id") == "icon-star"
        err = st.get("click_err_px") if isinstance(st.get("click_err_px"), (int, float)) else None
        return (ok, json.dumps(st, ensure_ascii=False), float(err) if err is not None else None)

    def _verify_recall() -> tuple[bool, str, float | None]:
        st = server.latest_state("web-context-recall")
        ok = st.get("recalled_id") == "msg-2" and st.get("wrong_action") is not True
        err = st.get("recall_click_err_px") if isinstance(st.get("recall_click_err_px"), (int, float)) else None
        return (ok, json.dumps(st, ensure_ascii=False), float(err) if err is not None else None)

    def _verify_toggle() -> tuple[bool, str, float | None]:
        st = server.latest_state("web-multi-toggle")
        states = st.get("states") or {}
        want = {"auto_update": False, "notify": False, "dark_mode": True, "autostart": False, "mute": False}
        ok = states == want
        return (ok, json.dumps(states, ensure_ascii=False), None)

    def _verify_calc(expected: float) -> Callable[[], tuple[bool, str, float | None]]:
        def _fn() -> tuple[bool, str, float | None]:
            raw, val = read_calculator_display()
            ok = val is not None and abs(val - expected) < 1e-6
            return (ok, f"display={raw!r} parsed={val} expected={expected}", None)
        return _fn

    def _verify_np_write() -> tuple[bool, str, float | None]:
        fp = SANDBOX_DIR / "note_write.txt"
        disk = read_sandbox_file_text(fp)
        ok = "鱼鱼基准测试-2026" in disk
        uia_txt = "" if ok else read_notepad_uia_text("note_write.txt")
        detail = f"disk={disk[:80]!r}" + (f" uia={uia_txt[:80]!r}" if uia_txt else "")
        return (ok, detail, None)

    def _verify_np_clear() -> tuple[bool, str, float | None]:
        fp = SANDBOX_DIR / "note_clear.txt"
        disk = read_sandbox_file_text(fp)
        ok = disk.strip() == ""
        uia_txt = "" if ok else read_notepad_uia_text("note_clear.txt")
        detail = f"disk_len={len(disk)} disk={disk[:60]!r}" + (f" uia_len={len(uia_txt)}" if uia_txt else "")
        return (ok, detail, None)

    return [
        {
            "id": "web-form",
            "category": "模拟表单",
            "goal": '在当前表单页面中填写：姓名“王泽阳”，邮箱“test@example.com”，角色选择“工程师”，勾选“同意服务条款”，最后点击“提交表单”按钮。',
            "setup": lambda: (server.reset_task("web-form"), _launch_app_url(f"{base_url}/form.html", "BENCH:web-form"))[1],
            "verify": _verify_form,
            "cleanup": _cleanup_browser,
        },
        {
            "id": "web-narrow-icon",
            "category": "窄图标精点",
            "goal": "在当前页面的工具栏里，精准点击橙色的五角星图标按钮。",
            "setup": lambda: (server.reset_task("web-narrow-icon"), _launch_app_url(f"{base_url}/icons.html", "BENCH:web-narrow-icon"))[1],
            "verify": _verify_icon,
            "cleanup": _cleanup_browser,
        },
        {
            "id": "web-context-recall",
            "category": "右键撤回页",
            "goal": '在当前聊天页面中，右键点击写着“明天放假”的消息气泡，并在弹出菜单里点击“撤回”。不要动其他消息。',
            "setup": lambda: (server.reset_task("web-context-recall"), _launch_app_url(f"{base_url}/chat.html", "BENCH:web-context-recall"))[1],
            "verify": _verify_recall,
            "cleanup": _cleanup_browser,
        },
        {
            "id": "web-multi-toggle",
            "category": "多行开关",
            "goal": '在当前设置列表中，只把“夜间模式”这一行的开关打开，不要改动其他任何开关。',
            "setup": lambda: (server.reset_task("web-multi-toggle"), _launch_app_url(f"{base_url}/toggles.html", "BENCH:web-multi-toggle"))[1],
            "verify": _verify_toggle,
            "cleanup": _cleanup_browser,
        },
        {
            "id": "calc-arith",
            "category": "计算器",
            "goal": "在当前打开的计算器窗口中计算 128 × 45 + 360，并按等号显示最终结果。",
            "setup": _setup_calc,
            "verify": _verify_calc(6120.0),
            "cleanup": _cleanup_calc,
        },
        {
            "id": "calc-sub",
            "category": "计算器",
            "goal": "在当前打开的计算器窗口中计算 240 - 65，并按等号显示最终结果。",
            "setup": _setup_calc,
            "verify": _verify_calc(175.0),
            "cleanup": _cleanup_calc,
        },
        {
            "id": "notepad-write",
            "category": "记事本",
            "goal": "在当前打开的记事本编辑区中输入“鱼鱼基准测试-2026”，然后按 Ctrl+S 保存文件。",
            "setup": lambda: _setup_notepad("note_write.txt", ""),
            "verify": _verify_np_write,
            "cleanup": lambda procs, hwnd: _cleanup_notepad("note_write.txt", procs, hwnd),
        },
        {
            "id": "notepad-clear",
            "category": "记事本",
            "goal": "清空当前记事本窗口中的全部文字内容，然后按 Ctrl+S 保存文件。",
            "setup": lambda: _setup_notepad("note_clear.txt", "旧草稿内容需要清空\n第二行测试内容"),
            "verify": _verify_np_clear,
            "cleanup": lambda procs, hwnd: _cleanup_notepad("note_clear.txt", procs, hwnd),
        },
    ]


# ---------------------------------------------------------------------------
# Runner & Reporter
# ---------------------------------------------------------------------------
def _make_cfg(args: argparse.Namespace) -> AppConfig:
    cfg = load_config(REPO_ROOT / "config.toml")
    cfg.agent.dry_run = False
    cfg.agent.auto_capture_screen = True
    cfg.agent.device_target = "windows"
    cfg.agent.proactive_screen_watch = False
    cfg.agent.early_action_on_partial = False
    cfg.agent.macro_replay_enabled = False  # Pure model baseline without memoized macro shortcuts
    cfg.agent.max_steps_per_task = int(args.max_steps)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.context.runs_dir = str(SESSIONS_DIR)
    if args.disable_second_look:
        cfg.agent.second_look_enabled = False
    if args.prompt_profile:
        cfg.agent.prompt_profile = args.prompt_profile
    if args.perception_tier:
        cfg.agent.perception_tier = args.perception_tier
    return cfg


def _extract_metrics(metrics_path: Path) -> dict[str, Any]:
    ttfts: list[float] = []
    prompt_tok = 0
    cached_tok = 0
    comp_tok = 0
    second_look_n = 0
    second_look_refines = 0
    tree_only_n = 0
    reflect_n = 0
    if metrics_path.exists():
        for ln in metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                o = json.loads(ln)
            except Exception:
                continue
            k = o.get("kind")
            if k == "llm_fast":
                if isinstance(o.get("ttft_ms"), (int, float)):
                    ttfts.append(float(o["ttft_ms"]))
                prompt_tok += int(o.get("prompt_tokens") or 0)
                cached_tok += int(o.get("cached_tokens") or 0)
                comp_tok += int(o.get("completion_tokens") or 0)
            elif k == "click_grounding" and o.get("event") == "second_look":
                second_look_n += 1
                if o.get("decision") == "refine":
                    second_look_refines += 1
            elif k == "perception_tier" and o.get("tier") == "tree_only":
                tree_only_n += 1
            elif k == "reflect":
                reflect_n += 1
    uncached = max(0, prompt_tok - cached_tok)
    est_cost = (
        uncached * _EST_INPUT_USD_PER_M
        + cached_tok * _EST_CACHED_USD_PER_M
        + comp_tok * _EST_OUTPUT_USD_PER_M
    ) / 1_000_000.0
    return {
        "ttft_avg_ms": round(statistics.mean(ttfts), 1) if ttfts else None,
        "ttft_med_ms": round(statistics.median(ttfts), 1) if ttfts else None,
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "completion_tokens": comp_tok,
        "cache_hit_pct": round((cached_tok / prompt_tok) * 100.0, 1) if prompt_tok > 0 else 0.0,
        "est_cost_usd": round(est_cost, 6),
        "second_look_calls": second_look_n,
        "second_look_refines": second_look_refines,
        "tree_only_steps": tree_only_n,
        "reflect_calls": reflect_n,
    }


async def run_live_task(
    task: dict[str, Any],
    cfg: AppConfig,
    *,
    run_tag: str,
    timeout_s: float,
) -> dict[str, Any]:
    task_id = task["id"]
    procs: list[subprocess.Popen[Any]] = []
    hwnd = 0
    rt: SkyDiveRuntime | None = None
    try:
        procs, hwnd = task["setup"]()
        sid = f"{run_tag}_{task_id}_{int(time.time())}"
        history = HistoryStore(SESSIONS_DIR, session_id=sid, include_legacy_sessions=False)
        executor = BenchWindowsExecutor(coord_space=cfg.agent.coord_space)
        seq = {"n": 0}

        def _frame_provider(_s: int) -> ScreenFrame:
            seq["n"] += 1
            return capture_platform_screen(
                target="windows",
                max_edge=cfg.agent.watch_max_edge,
                jpeg_quality=cfg.agent.jpeg_quality,
                seq=seq["n"],
                capture_mode="primary",
                capture_display=0,
            )

        rt = SkyDiveRuntime(
            cfg,
            asr=MockASR(),
            executor=executor,
            history=history,
            frame_provider=_frame_provider,
            fresh_frame_provider=_frame_provider,
        )
        t0 = time.perf_counter()
        timed_out = False
        agent_status = "unknown"
        total_steps = 0
        actions_count = 0
        try:
            res = await asyncio.wait_for(
                rt.submit_text(task["goal"], source="text", wait=True),
                timeout=timeout_s,
            )
            agent_status = str(res.get("status") or "unknown")
            total_steps = int(res.get("total_steps") or 0)
            for st in res.get("steps") or []:
                actions_count += len([a for a in (st.get("actions") or []) if a.get("verb") not in ("noop", "done", "say")])
        except TimeoutError:
            timed_out = True
            agent_status = "timeout"
            await rt.stop_current(reason="bench_timeout")
        elapsed_s = round(time.perf_counter() - t0, 2)

        # Verify externally from ground-truth state
        passed, detail, click_err_px = task["verify"]()
        m = _extract_metrics(history.metrics_path)
        return {
            "task_id": task_id,
            "category": task["category"],
            "passed": bool(passed),
            "agent_status": agent_status,
            "timed_out": timed_out,
            "elapsed_s": elapsed_s,
            "steps": total_steps,
            "actions_count": actions_count,
            "click_err_px": click_err_px,
            "verify_detail": detail,
            **m,
        }
    finally:
        if rt is not None:
            try:
                await rt.aclose()
            except Exception:
                pass
        try:
            task["cleanup"](procs, hwnd)
        except Exception:
            pass


def run_dry_self_test(server: BenchHTTPServer, base_url: str) -> int:
    """Validate mock HTML assets, HTTP telemetry endpoint, Calc parser, and disk verifier offline."""
    import httpx

    print("=== DRY SELF-TEST ===")
    with httpx.Client(trust_env=False, timeout=5.0) as client:
        for fname in MOCK_PAGES:
            r = client.get(f"{base_url}/{fname}")
            assert r.status_code == 200 and "yu-control bench" in r.text, f"bad asset {fname}: {r.status_code}"
        print(f"  [OK] {len(MOCK_PAGES)} mock HTML pages served on {base_url}")

        server.reset_task("web-form")
        rp = client.post(
            f"{base_url}/__bench/event?task=web-form",
            json={"name": "王泽阳", "email": "test@example.com", "role": "engineer", "agree": True, "submitted": True},
        )
        assert rp.status_code == 204
    assert server.latest_state("web-form")["submitted"] is True
    print("  [OK] HTTP DOM telemetry POST/read verified")

    assert parse_calculator_number("显示为 6,120") == 6120.0
    assert parse_calculator_number("Display is 175") == 175.0
    assert parse_calculator_number("显示为 -42.5") == -42.5
    print("  [OK] Calculator UIA parser verified (zh-CN + en-US)")

    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    tmp_np = SANDBOX_DIR / "_dry_check.txt"
    tmp_np.write_text("鱼鱼基准测试-2026", encoding="utf-8")
    assert "鱼鱼基准测试-2026" in read_sandbox_file_text(tmp_np, wait_s=0.1)
    tmp_np.unlink(missing_ok=True)
    print("  [OK] Notepad sandbox disk verifier verified")

    browser = find_browser_exe()
    print(f"  [INFO] Browser detected: {browser}")
    print(f"  [INFO] Git HEAD: {git_short_sha()} | Screen bounds: {get_windows_primary_bounds() if _IS_WIN else 'non-win'}")
    print("DRY SELF-TEST PASSED!")
    return 0


def summarize_results(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    passed_n = sum(1 for r in rows if r["passed"])
    total_n = len(rows)
    elapsed_vals = [r["elapsed_s"] for r in rows]
    ttft_vals = [r["ttft_avg_ms"] for r in rows if isinstance(r.get("ttft_avg_ms"), (int, float))]
    err_vals = [r["click_err_px"] for r in rows if isinstance(r.get("click_err_px"), (int, float))]
    total_pt = sum(int(r.get("prompt_tokens") or 0) for r in rows)
    total_ct = sum(int(r.get("cached_tokens") or 0) for r in rows)
    total_ot = sum(int(r.get("completion_tokens") or 0) for r in rows)
    total_cost = sum(float(r.get("est_cost_usd") or 0.0) for r in rows)
    return {
        **meta,
        "summary": {
            "passed": passed_n,
            "total": total_n,
            "pass_rate_pct": round((passed_n / total_n) * 100.0, 1) if total_n else 0.0,
            "avg_elapsed_s": round(statistics.mean(elapsed_vals), 2) if elapsed_vals else 0.0,
            "total_elapsed_s": round(sum(elapsed_vals), 2),
            "avg_ttft_ms": round(statistics.mean(ttft_vals), 1) if ttft_vals else None,
            "avg_click_err_px": round(statistics.mean(err_vals), 1) if err_vals else None,
            "prompt_tokens": total_pt,
            "cached_tokens": total_ct,
            "completion_tokens": total_ot,
            "cache_hit_pct": round((total_ct / total_pt) * 100.0, 1) if total_pt > 0 else 0.0,
            "est_cost_usd": round(total_cost, 6),
        },
        "tasks": rows,
    }


def print_comparison(curr: dict[str, Any], base_path: Path) -> None:
    if not base_path.exists():
        print(f"[WARN] Baseline not found: {base_path}")
        return
    base = json.loads(base_path.read_text(encoding="utf-8"))
    bs, cs = base.get("summary", {}), curr.get("summary", {})
    print(f"\n=== COMPARE vs {base.get('git_sha')} ({base_path.name}) ===")
    print(f"  Pass rate : {bs.get('passed')}/{bs.get('total')} ({bs.get('pass_rate_pct')}%) -> {cs.get('passed')}/{cs.get('total')} ({cs.get('pass_rate_pct')}%)")
    print(f"  Avg time  : {bs.get('avg_elapsed_s')}s -> {cs.get('avg_elapsed_s')}s")
    print(f"  Avg TTFT  : {bs.get('avg_ttft_ms')}ms -> {cs.get('avg_ttft_ms')}ms")
    print(f"  Cache hit : {bs.get('cache_hit_pct')}% -> {cs.get('cache_hit_pct')}%")
    print(f"  Click err : {bs.get('avg_click_err_px')}px -> {cs.get('avg_click_err_px')}px")
    b_map = {t["task_id"]: t for t in base.get("tasks", [])}
    for t in curr.get("tasks", []):
        bt = b_map.get(t["task_id"])
        if not bt:
            continue
        mark = "=" if bt["passed"] == t["passed"] else ("UP" if t["passed"] else "REGRESS")
        print(f"  - {t['task_id']:18s}: {bt['passed']}({bt['elapsed_s']}s) -> {t['passed']}({t['elapsed_s']}s) [{mark}]")


def main() -> int:
    parser = argparse.ArgumentParser(description="yu-control objective end-state benchmark (bench_v2_suite)")
    parser.add_argument("--mode", choices=("dry", "live"), default="dry")
    parser.add_argument("--only", default="", help="Comma-separated task IDs to run")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=55.0)
    parser.add_argument("--save-baseline", nargs="?", const="AUTO", default=None)
    parser.add_argument("--compare", default="")
    parser.add_argument("--disable-second-look", action="store_true")
    parser.add_argument("--prompt-profile", default="")
    parser.add_argument("--perception-tier", default="")
    args = parser.parse_args()

    enable_dpi_awareness()
    BENCH_ROOT.mkdir(parents=True, exist_ok=True)
    server = BenchHTTPServer(WEB_DIR)
    base_url = server.start()
    try:
        if args.mode == "dry":
            return run_dry_self_test(server, base_url)

        browser = find_browser_exe()
        all_tasks = build_tasks(server, base_url, browser)
        if args.only:
            want = {x.strip() for x in args.only.split(",") if x.strip()}
            all_tasks = [t for t in all_tasks if t["id"] in want]
        if not all_tasks:
            print("No tasks matched --only filter.")
            return 2

        cfg = _make_cfg(args)
        sha = git_short_sha()
        run_tag = f"bench_{sha}_{int(time.time())}"
        print(
            f"=== yu-control bench_v2_suite (HEAD={sha}, model={cfg.llm.model}, "
            f"reflect={cfg.agent.reflect_mode}, prompt={cfg.agent.prompt_profile}, "
            f"tier={cfg.agent.perception_tier}, second_look={cfg.agent.second_look_enabled}) ===",
            flush=True,
        )

        rows: list[dict[str, Any]] = []
        for rep in range(1, max(1, args.repeats) + 1):
            for t in all_tasks:
                print(f"\n[rep {rep}] Running {t['id']} ({t['category']}) ...", flush=True)
                row = asyncio.run(run_live_task(t, cfg, run_tag=f"{run_tag}_r{rep}", timeout_s=args.timeout))
                row["repeat"] = rep
                rows.append(row)
                status = "PASS" if row["passed"] else "FAIL"
                err_s = f" err={row['click_err_px']}px" if row["click_err_px"] is not None else ""
                print(
                    f"  -> {status} | {row['elapsed_s']}s | steps={row['steps']} | "
                    f"ttft={row['ttft_avg_ms']}ms | cache={row['cache_hit_pct']}%{err_s} | {row['verify_detail'][:160]}",
                    flush=True,
                )

        meta = {
            "git_sha": sha,
            "run_tag": run_tag,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config_snapshot": {
                "model": cfg.llm.model,
                "dialect": cfg.llm.dialect,
                "reflect_mode": cfg.agent.reflect_mode,
                "reflect_reasoning_effort": cfg.llm.reflect_reasoning_effort,
                "prompt_profile": cfg.agent.prompt_profile,
                "perception_tier": cfg.agent.perception_tier,
                "second_look_enabled": cfg.agent.second_look_enabled,
                "max_edge": cfg.agent.watch_max_edge,
                "jpeg_quality": cfg.agent.jpeg_quality,
                "max_steps": cfg.agent.max_steps_per_task,
                "browser": browser,
            },
        }
        report = summarize_results(rows, meta)
        with RESULTS_JSONL.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(report, ensure_ascii=False) + "\n")

        s = report["summary"]
        print("\n=== BENCH SUMMARY ===")
        print(
            f"  Score: {s['passed']}/{s['total']} ({s['pass_rate_pct']}%) | "
            f"Total: {s['total_elapsed_s']}s (avg {s['avg_elapsed_s']}s) | "
            f"TTFT avg: {s['avg_ttft_ms']}ms | Cache hit: {s['cache_hit_pct']}% | "
            f"Click err avg: {s['avg_click_err_px']}px | Est cost: ~${s['est_cost_usd']:.5f}"
        )

        if args.save_baseline is not None:
            BASELINES_DIR.mkdir(parents=True, exist_ok=True)
            out_path = BASELINES_DIR / f"baseline_{sha}.json" if args.save_baseline == "AUTO" else Path(args.save_baseline)
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  Saved baseline: {out_path}")

        if args.compare:
            print_comparison(report, Path(args.compare))
        return 0
    finally:
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
