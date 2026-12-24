"""Reliable Windows launcher: start the local brain, wait for /health, then open the UI.

Keeps the brain log and UI log under %LOCALAPPDATA%\\MiniSkydive\\logs. If a
brain is already answering on the port, the UI attaches to it instead of
starting a second one. A brain started here is shut down when the UI exits.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "MiniSkydive"
    return Path.home() / ".local" / "share" / "skydive-agent"


def _message(text: str) -> None:
    print(text, flush=True)
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, text, "鱼control", 0x10)  # type: ignore[attr-defined]
        except Exception:
            pass


def _rotate_log(path: Path, max_bytes: int = 5 * 1024 * 1024) -> None:
    """Keep the active log bounded so long-running sessions do not grow forever."""
    try:
        if path.is_file() and path.stat().st_size > max_bytes:
            backup = path.with_suffix(path.suffix + ".1")
            if backup.exists():
                backup.unlink()
            path.replace(backup)
    except OSError:
        pass


def _tail(path: Path, limit: int = 1600) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        return text[-limit:].strip()
    except OSError:
        return ""


def _healthy(port: int) -> bool:
    try:
        with NO_PROXY.open(f"http://127.0.0.1:{port}/health", timeout=0.7) as resp:
            return int(getattr(resp, "status", 200)) == 200
    except Exception:
        return False


def _request_shutdown(port: int) -> None:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/shutdown",
            data=json.dumps({"force": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        NO_PROXY.open(req, timeout=1.5).read()
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    port = int(os.environ.get("PORT_BRAIN", "8790"))
    dry_run = "--dry-run" in args or os.environ.get("SKYDIVE_DRY_RUN", "").lower() in {"1", "true", "yes", "on"}
    adopt_requested = "--adopt-backend" in args
    logs = _data_dir() / "logs"
    try:
        logs.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    brain_log_path = logs / "brain.log"
    ui_log_path = logs / "ui.log"

    _rotate_log(brain_log_path)
    _rotate_log(ui_log_path)
    handoff_marker = logs / ".admin_handoff"
    adopt_brain = False
    if adopt_requested or handoff_marker.exists():
        if _healthy(port):
            adopt_brain = True
            try:
                handoff_marker.unlink(missing_ok=True)
            except OSError:
                pass
        else:
            try:
                handoff_marker.unlink(missing_ok=True)
            except OSError:
                pass

    owned = adopt_brain
    brain: subprocess.Popen | None = None
    ui: subprocess.Popen | None = None
    brain_log = None
    ui_log = None
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    brain_python = sys.executable
    if sys.platform == "win32" and Path(brain_python).name.lower() == "pythonw.exe":
        sibling = Path(brain_python).with_name("python.exe")
        if sibling.is_file():
            brain_python = str(sibling)
    try:
        if not _healthy(port) and not adopt_brain:
            cmd = [
                brain_python,
                "-m",
                "skydive_agent.cli",
                "serve",
                "--config",
                "config.toml",
                "--target",
                "windows",
                "--port",
                str(port),
            ]
            if dry_run:
                cmd.append("--dry-run")
            brain_log = brain_log_path.open("a", encoding="utf-8", buffering=1)
            brain_log.write(f"\n=== launcher start {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
            brain_log.flush()
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            brain = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdin=subprocess.DEVNULL,
                stdout=brain_log,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=creationflags,
            )
            owned = True
            deadline = time.monotonic() + 45.0
            while time.monotonic() < deadline:
                if brain.poll() is not None:
                    detail = _tail(brain_log_path)
                    _message(f"鱼control Brain 启动失败（退出码 {brain.returncode}）。\n\n{detail}")
                    return 1
                if _healthy(port):
                    break
                time.sleep(0.25)
            else:
                detail = _tail(brain_log_path)
                _message(f"鱼control Brain 在 45 秒内未就绪。\n\n{detail}")
                return 1

        ui_log = ui_log_path.open("a", encoding="utf-8", buffering=1)
        ui_log.write(f"\n=== UI start {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        ui_log.flush()
        ui_cmd = [
            sys.executable,
            str(ROOT / "windows" / "miniskydive_win.py"),
            "--url",
            f"ws://127.0.0.1:{port}/v1/session",
        ]
        if owned:
            ui_cmd.append("--owns-backend")
        ui = subprocess.Popen(
            ui_cmd,
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=ui_log,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        return int(ui.wait())
    except Exception as exc:
        _message(f"鱼control 启动失败：{type(exc).__name__}: {exc}")
        return 1
    finally:
        if ui is not None and ui.poll() is None:
            ui.terminate()
        skip_shutdown = False
        if owned and not adopt_brain and handoff_marker.exists():
            # UI requested an elevated relaunch; wait for the new launcher to adopt the brain.
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline and handoff_marker.exists():
                time.sleep(0.2)
            skip_shutdown = True
        if owned and not skip_shutdown:
            _request_shutdown(port)
            if brain is not None:
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline and brain.poll() is None:
                    time.sleep(0.1)
                if brain.poll() is None:
                    try:
                        brain.terminate()
                        brain.wait(timeout=3.0)
                    except Exception:
                        try:
                            brain.kill()
                        except Exception:
                            pass
        for handle in (brain_log, ui_log):
            try:
                if handle is not None:
                    handle.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
