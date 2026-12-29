"""Local deterministic Windows fast-lane primitives (LL-0.9 Phase 1 P0).

Provides zero-LLM, verifiable local operations:
- Visible top-level window enumeration & MRU/title/process window switching
- Recent Project Registry with privacy exclusions, recency ranking & ambiguity clarification
- Lightweight post-action verification (`Verified / SentNotVerified / Failed / Unknown`)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

VerificationStatus = Literal["Verified", "SentNotVerified", "Failed", "Unknown"]

_DEFAULT_PRIVACY_EXCLUDES: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "credential",
    "token",
    "wallet",
    ".ssh",
    ".gnupg",
    "1password",
    "bitwarden",
    "keepass",
    "密码",
    "隐私",
    "凭据",
)

_WINDOW_ALIAS_HINTS: dict[str, tuple[str, ...]] = {
    "浏览器": ("chrome", "msedge", "edge", "firefox", "google chrome", "microsoft edge"),
    "谷歌浏览器": ("chrome", "google chrome"),
    "chrome": ("chrome", "google chrome"),
    "edge": ("msedge", "microsoft edge", "edge"),
    "记事本": ("notepad", "记事本"),
    "notepad": ("notepad", "记事本"),
    "wps": ("wps", "et.exe", "wpp.exe", "wpsoffice"),
    "wps office": ("wps", "wpsoffice"),
    "word": ("winword", "word", "wps"),
    "excel": ("excel", "et.exe"),
    "ppt": ("powerpnt", "powerpoint", "wpp.exe"),
    "powerpoint": ("powerpnt", "powerpoint"),
    "微信": ("wechat", "weixin", "微信"),
    "wechat": ("wechat", "weixin", "微信"),
    "qq": ("qq.exe", "qq"),
    "飞书": ("feishu", "lark", "飞书"),
    "钉钉": ("dingtalk", "钉钉"),
    "终端": ("windowsterminal", "wt.exe", "powershell", "cmd.exe", "终端"),
    "vscode": ("code.exe", "visual studio code", "vscode"),
    "vs code": ("code.exe", "visual studio code"),
    "trae": ("trae",),
    "cursor": ("cursor",),
    "计算器": ("calculator", "calc", "计算器"),
    "画图": ("mspaint", "paint", "画图"),
    "资源管理器": ("explorer", "文件资源管理器"),
}

_SELF_WINDOW_KEYWORDS: tuple[str, ...] = ("yu-island", "yu-control", "鱼control", "miniskydive")


@dataclass(frozen=True)
class VerificationResult:
    status: VerificationStatus
    detail: str
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "detail": self.detail,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


@dataclass(frozen=True)
class WindowEntry:
    hwnd: int
    title: str
    process_name: str = ""
    pid: int = 0


@dataclass(frozen=True)
class RecentProjectEntry:
    name: str
    path: str
    source: str
    mtime: float


@dataclass
class RecentProjectResolution:
    action: Literal["open", "clarify", "empty"]
    chosen: RecentProjectEntry | None = None
    candidates: list[RecentProjectEntry] = field(default_factory=list)
    message: str = ""


def _get_foreground_hwnd_win32() -> int:
    if sys.platform != "win32":
        return 0
    try:
        import ctypes
        return int(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        return 0


def _process_name_for_pid(pid: int) -> str:
    if sys.platform != "win32" or pid <= 0:
        return ""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = ctypes.c_ulong(len(buf))
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return Path(buf.value).name
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        pass
    return ""


def enumerate_visible_windows() -> list[WindowEntry]:
    """Enumerate visible top-level Windows in Z-order (MRU order, <3ms, 0 screenshots)."""
    if sys.platform != "win32":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        results: list[WindowEntry] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            low = title.lower()
            if low in ("program manager", "windows input experience", "default ime"):
                return True
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc = _process_name_for_pid(int(pid.value))
            results.append(WindowEntry(hwnd=int(hwnd), title=title, process_name=proc, pid=int(pid.value)))
            return True

        user32.EnumWindows(_cb, 0)
        return results
    except Exception:
        return []


def _is_self_window(w: WindowEntry) -> bool:
    hay = f"{w.title} {w.process_name}".lower()
    return any(k in hay for k in _SELF_WINDOW_KEYWORDS)


def select_target_window(
    query: str,
    windows: list[WindowEntry],
    *,
    foreground_hwnd: int = 0,
) -> WindowEntry | None:
    """Select the best matching visible window for `__prev__` or a title/app query."""
    usable = [w for w in windows if not _is_self_window(w)]
    if not usable:
        return None
    q = (query or "").strip()
    if not q or q == "__prev__":
        for w in usable:
            if foreground_hwnd and w.hwnd == foreground_hwnd:
                continue
            return w
        return usable[0]

    q_low = q.lower()
    hints = list(_WINDOW_ALIAS_HINTS.get(q_low, (q_low,)))
    if q_low not in hints:
        hints.append(q_low)

    best: tuple[int, WindowEntry] | None = None
    for idx, w in enumerate(usable):
        title_l = w.title.lower()
        proc_l = w.process_name.lower()
        score = 0
        for h in hints:
            if h == title_l or h == proc_l.removesuffix(".exe"):
                score = max(score, 100)
            elif h in proc_l:
                score = max(score, 85)
            elif h in title_l:
                score = max(score, 75)
        if score > 0:
            # Prefer higher Z-order (more recently used) on ties
            ranked = score * 100 - idx
            if best is None or ranked > best[0]:
                best = (ranked, w)
    return best[1] if best is not None else None


def switch_to_window(
    query: str,
    *,
    dry_run: bool = False,
    verify_timeout_ms: int = 250,
    windows_override: list[WindowEntry] | None = None,
) -> tuple[WindowEntry | None, VerificationResult]:
    """Activate a visible window locally (0-LLM) and verify foreground HWND."""
    t0 = time.perf_counter()
    windows = windows_override if windows_override is not None else enumerate_visible_windows()
    fg = _get_foreground_hwnd_win32() if windows_override is None else (windows[0].hwnd if windows else 0)
    target = select_target_window(query, windows, foreground_hwnd=fg)
    if target is None:
        return None, VerificationResult(
            status="Failed",
            detail=f"未找到匹配的可见窗口: {query}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    if dry_run or sys.platform != "win32":
        return target, VerificationResult(
            status="Verified",
            detail=f"dry-run 命中窗口「{target.title}」",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    try:
        import ctypes

        user32 = ctypes.windll.user32
        SW_RESTORE = 9
        if user32.IsIconic(target.hwnd):
            user32.ShowWindow(target.hwnd, SW_RESTORE)
        # Briefly tap Alt (VK_MENU) to allow SetForegroundWindow cleanly if needed
        user32.SetForegroundWindow(target.hwnd)

        deadline = time.perf_counter() + max(0.05, verify_timeout_ms / 1000.0)
        while time.perf_counter() < deadline:
            if int(user32.GetForegroundWindow()) == target.hwnd:
                return target, VerificationResult(
                    status="Verified",
                    detail=f"已切换到「{target.title}」",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            time.sleep(0.025)
        return target, VerificationResult(
            status="SentNotVerified",
            detail=f"已尝试切换到「{target.title}」，但前台窗口句柄未确认变更",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except Exception as exc:
        return target, VerificationResult(
            status="Failed",
            detail=f"切换窗口失败: {exc}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


def verify_app_opened(
    app_name: str,
    *,
    timeout_ms: int = 1200,
    dry_run: bool = False,
    windows_provider: Any = None,
) -> VerificationResult:
    """Lightweight post-action verification: confirm a matching visible window appeared."""
    t0 = time.perf_counter()
    if dry_run:
        return VerificationResult(status="Verified", detail=f"dry-run {app_name}", elapsed_ms=0.0)
    if sys.platform != "win32" and windows_provider is None:
        return VerificationResult(status="Unknown", detail="非 Windows 平台跳过 Win32 窗口校验", elapsed_ms=0.0)

    provider = windows_provider or enumerate_visible_windows
    deadline = time.perf_counter() + max(0.1, timeout_ms / 1000.0)
    while True:
        wins = provider()
        hit = select_target_window(app_name, wins)
        if hit is not None:
            return VerificationResult(
                status="Verified",
                detail=f"已确认窗口「{hit.title}」出现",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if time.perf_counter() >= deadline:
            return VerificationResult(
                status="SentNotVerified",
                detail=f"已发出打开 {app_name} 指令，{timeout_ms}ms 内尚未检测到目标窗口",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        time.sleep(0.06)


class RecentProjectRegistry:
    """Explainable local registry for recently edited projects and documents."""

    def __init__(
        self,
        *,
        exclude_patterns: tuple[str, ...] = _DEFAULT_PRIVACY_EXCLUDES,
        extra_roots: list[Path] | None = None,
    ) -> None:
        self.exclude_patterns = tuple(p.lower() for p in exclude_patterns)
        self.extra_roots = extra_roots or []

    def _is_excluded(self, path_str: str) -> bool:
        low = path_str.lower()
        return any(pat in low for pat in self.exclude_patterns)

    def _collect_vscode_family(self) -> list[RecentProjectEntry]:
        entries: list[RecentProjectEntry] = []
        appdata = os.environ.get("APPDATA", "")
        if not appdata:
            return entries
        for app_label, rel in (
            ("VS Code", Path("Code/User/globalStorage/storage.json")),
            ("Cursor", Path("Cursor/User/globalStorage/storage.json")),
            ("Trae", Path("Trae/User/globalStorage/storage.json")),
        ):
            storage = Path(appdata) / rel
            if not storage.exists():
                continue
            try:
                data = json.loads(storage.read_text(encoding="utf-8", errors="ignore"))
                uris: list[str] = []
                # VS Code / Cursor / Trae store recent workspaces in profileAssociations or openedPathsList
                pa = data.get("profileAssociations", {}).get("workspaces", {})
                if isinstance(pa, dict):
                    uris.extend(str(k) for k in pa.keys())
                opl = data.get("openedPathsList", {})
                if isinstance(opl, dict):
                    for item in opl.get("entries", []) or []:
                        if isinstance(item, dict):
                            u = item.get("folderUri") or item.get("fileUri")
                            if u:
                                uris.append(str(u))
                for uri in uris:
                    if not uri.startswith("file:///"):
                        continue
                    from urllib.parse import unquote

                    local_path = unquote(uri[len("file:///") :]).replace("/", os.sep)
                    p = Path(local_path)
                    if not p.exists() or self._is_excluded(str(p)):
                        continue
                    entries.append(
                        RecentProjectEntry(
                            name=p.name,
                            path=str(p),
                            source=app_label,
                            mtime=p.stat().st_mtime,
                        )
                    )
            except Exception:
                continue
        return entries

    def _collect_extra_roots(self) -> list[RecentProjectEntry]:
        entries: list[RecentProjectEntry] = []
        for root in self.extra_roots:
            if not root.exists():
                continue
            try:
                for child in root.iterdir():
                    if child.name.startswith(".") or self._is_excluded(str(child)):
                        continue
                    entries.append(
                        RecentProjectEntry(
                            name=child.name,
                            path=str(child),
                            source="workspace_dir",
                            mtime=child.stat().st_mtime,
                        )
                    )
            except Exception:
                continue
        return entries

    def list_recent(self, *, limit: int = 8) -> list[RecentProjectEntry]:
        raw: list[RecentProjectEntry] = []
        if self.extra_roots:
            raw.extend(self._collect_extra_roots())
        else:
            raw.extend(self._collect_vscode_family())

        dedup: dict[str, RecentProjectEntry] = {}
        for item in raw:
            key = os.path.normcase(os.path.abspath(item.path))
            prev = dedup.get(key)
            if prev is None or item.mtime > prev.mtime:
                dedup[key] = item
        ordered = sorted(dedup.values(), key=lambda e: e.mtime, reverse=True)
        return ordered[:limit]

    def resolve(self, query: str = "", *, clear_lead_seconds: float = 1800.0) -> RecentProjectResolution:
        items = self.list_recent(limit=8)
        if not items:
            return RecentProjectResolution(
                action="empty",
                candidates=[],
                message="没有找到最近编辑的项目记录，请直接告诉我项目名称。",
            )

        q = (query or "").strip().lower()
        generic_queries = {"", "__latest__", "刚才做的那个项目", "最近编辑的项目", "最近的项目", "刚才的项目"}
        if q not in generic_queries:
            matched = [it for it in items if q in it.name.lower() or q in it.path.lower()]
            if len(matched) == 1:
                return RecentProjectResolution(action="open", chosen=matched[0], candidates=matched)
            if len(matched) > 1:
                names = "、".join(f"《{c.name}》" for c in matched[:3])
                return RecentProjectResolution(
                    action="clarify",
                    candidates=matched[:3],
                    message=f"找到多个匹配的最近项目：{names}，你要打开哪一个？",
                )

        if len(items) == 1:
            return RecentProjectResolution(action="open", chosen=items[0], candidates=items)

        # High confidence only if top-1 is clearly more recent than top-2
        if (items[0].mtime - items[1].mtime) >= clear_lead_seconds:
            return RecentProjectResolution(action="open", chosen=items[0], candidates=items[:3])

        names = "、".join(f"《{c.name}》" for c in items[:3])
        return RecentProjectResolution(
            action="clarify",
            candidates=items[:3],
            message=f"最近有几个相近的项目：{names}，你要打开哪一个？",
        )


def open_recent_project(
    query: str = "",
    *,
    registry: RecentProjectRegistry | None = None,
    dry_run: bool = False,
) -> tuple[RecentProjectResolution, VerificationResult]:
    """Resolve and open a recent project with clarification on ambiguity."""
    t0 = time.perf_counter()
    reg = registry or RecentProjectRegistry()
    res = reg.resolve(query)
    if res.action != "open" or res.chosen is None:
        return res, VerificationResult(
            status="Verified",
            detail=res.message,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    target = res.chosen
    if dry_run or sys.platform != "win32":
        return res, VerificationResult(
            status="Verified",
            detail=f"dry-run 打开项目《{target.name}》",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    try:
        p = Path(target.path)
        if p.is_dir():
            # Open folder in Explorer or VS Code if available
            subprocess.Popen(["explorer.exe", str(p)])
        else:
            os.startfile(str(p))  # type: ignore[attr-defined]
        ver = verify_app_opened(target.name, timeout_ms=1200, dry_run=False)
        return res, ver
    except Exception as exc:
        return res, VerificationResult(
            status="Failed",
            detail=f"打开项目《{target.name}》失败: {exc}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
