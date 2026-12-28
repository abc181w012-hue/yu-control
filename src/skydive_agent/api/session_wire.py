"""Wire framing, command translation, ink geometry, and action dispatch for `/v1/session`."""
from __future__ import annotations

import json
import math
import re
import struct
import sys
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from ..actions.executor import (
    ActionExecutor,
    MacOSExecutor,
    _catmull_rom_smooth,
    make_platform_executor,
)
from ..agent.runtime import _OVERLAY_VERBS
from ..types import ActionCommand, ActionResult, ScreenFrame

if TYPE_CHECKING:
    from .skydive_session import SkydiveAppSession

MEDIA_HEADER = struct.Struct(">BdI")
MODES = {"dry-run", "background", "drive"}
_VOICE_FILLERS = {
    "嗯", "啊", "呃", "哦", "唉", "喂", "我", "白", "嗯嗯", "啊啊", "哎呀", "うん", "ん", "あ", "は", "な", "の",
    "uh", "um", "hm", "hmm", "ah", "oh", "o", "h", "okay", "ok", "yeah", "yep", "yes", "no", "ja",
    "right", "thank", "thanks", "can", "too", "p", "pp", "ppp", "a", "i", "you", "but", "maybe", "finish", "ug",
    "the", "so", "by", "to", "it", "is", "in", "on", "at", "of", "and", "or",
}
_INCOMPLETE_PARTIAL_PREFIXES = {
    "你好", "你好帮", "你好帮我", "你好帮我把", "你好请", "你好请帮我",
    "帮我", "帮我把", "帮我看", "帮我看看", "请帮我", "请帮我把", "请问", "我说的是", "我说", "我想", "那个", "就是",
}
_CJK_OR_LATIN_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")


def _is_voice_filler(text: str) -> bool:
    cleaned = text.strip().strip("。，！？,.!?…~～、 ")
    if not cleaned:
        return True
    if cleaned.lower() in _VOICE_FILLERS:
        return True
    if len(cleaned) <= 18 and not _CJK_OR_LATIN_RE.search(cleaned):
        return True
    return False


def _redact_action_for_log(raw: str) -> str:
    """Mask typed text in logs so passwords or private messages are not persisted in brain.log."""
    s = str(raw or "")
    m = re.match(r"^(\s*type\s+)(.*)$", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return f'{m.group(1)}"<redacted {len(m.group(2))} chars>"'
    m_st = re.match(r"^(\s*set_text\s+(?:id=)?#?\d+\s+)(.*)$", s, flags=re.IGNORECASE | re.DOTALL)
    if m_st:
        return f'{m_st.group(1)}"<redacted {len(m_st.group(2))} chars>"'
    return s


def _is_privacy_sensitive_title(title: str, keywords: list[str]) -> bool:
    low = (title or "").strip().lower()
    if not low:
        return False
    return any(str(k).strip() and str(k).strip().lower() in low for k in keywords or [])


def _foreground_window_title() -> str:
    if sys.platform != "win32":
        return ""
    try:
        import ctypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = int(user32.GetWindowTextLengthW(hwnd))
        buf = ctypes.create_unicode_buffer(max(1, length + 1))
        user32.GetWindowTextW(hwnd, buf, max(1, length + 1))
        return buf.value
    except Exception:
        return ""


def _is_incomplete_partial_prefix(text: str) -> bool:
    """Filter bare greetings/lead-ins during mid-speech partial ASR so they don't waste LLM calls."""
    compact = re.sub(r"[\s。，！？,.!?…~～、]+", "", text or "")
    return compact in _INCOMPLETE_PARTIAL_PREFIXES


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Fast linear PCM16 mono resampler (e.g. 24 kHz App mic -> 16 kHz Silero VAD)."""
    if src_rate == dst_rate or len(pcm) < 4:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n_src = samples.shape[0]
    n_dst = max(1, int(round(n_src * dst_rate / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, num=n_src, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
    out = np.interp(x_new, x_old, samples)
    return np.clip(np.round(out), -32768, 32767).astype(np.int16).tobytes()


def _frame_size(frame: ScreenFrame | None) -> tuple[int, int]:
    return (
        frame.width if frame and frame.width > 0 else 1470,
        frame.height if frame and frame.height > 0 else 956,
    )


def _pixel(value: float, size: int, coord_space: str) -> int:
    px = value if coord_space == "pixel" else value / 1000.0 * (size - 1)
    return max(0, min(size - 1, round(px)))


def _ink_payload(
    cmd: ActionCommand,
    frame: ScreenFrame | None,
    coord_space: str,
    model_frame: ScreenFrame | None = None,
) -> dict[str, Any]:
    """Send both screenshot pixels and unit coordinates for clients without a capture mapping."""
    shape, args = cmd.verb.lower(), cmd.args
    params: dict[str, Any] = {}
    payload: dict[str, Any] = {"shape": shape, "params": params}
    if "color" in args:
        payload["color"] = args["color"]
    if "ttl" in args:
        payload["ttl_ms"] = int(args["ttl"])
    if shape in ("caption", "label"):
        params["text"] = args["text"]
    if shape in ("clear", "caption"):
        return payload

    w, h = _frame_size(frame)
    src_w = model_frame.width if model_frame and model_frame.width > 0 else w
    src_h = model_frame.height if model_frame and model_frame.height > 0 else h
    params.update(frame_w=w, frame_h=h)

    def _scaled_px(value: float, size: int, src_size: int) -> int:
        if coord_space == "pixel" and src_size != size:
            return _pixel(float(value) * (size / float(src_size)), size, "pixel")
        return _pixel(float(value), size, coord_space)

    def norm(value: float, src_size: int) -> float:
        return min(1.0, max(0.0, float(value) / (src_size if coord_space == "pixel" else 1000.0)))

    if shape == "label":
        x, y = args["x"], args["y"]
        params.update(
            x=_scaled_px(x, w, src_w),
            y=_scaled_px(y, h, src_h),
            nx=norm(x, src_w),
            ny=norm(y, src_h),
            bg=args.get("bg", True),
        )
    else:
        params["points"] = [[_scaled_px(x, w, src_w), _scaled_px(y, h, src_h)] for x, y in args["points"]]
        params["norm_points"] = [[norm(x, src_w), norm(y, src_h)] for x, y in args["points"]]
        if "width" in args:
            params["width"] = args["width"]
    return payload


def translate_command_to_skydive(
    cmd: ActionCommand,
    frame: ScreenFrame | None,
    *,
    display_id: int = 0,
    coord_space: str = "normalized",
    model_frame: ScreenFrame | None = None,
    normalized_pointer_offset: tuple[float, float] = (0.0, 0.0),
) -> tuple[str | None, dict[str, Any] | None]:
    """Translate an ActionCommand into desktop client wire command syntax."""
    verb = cmd.verb.lower()
    args = cmd.args
    w, h = _frame_size(frame)
    src_w = model_frame.width if model_frame and model_frame.width > 0 else w
    src_h = model_frame.height if model_frame and model_frame.height > 0 else h

    def _px(nx: Any, ny: Any) -> tuple[int, int]:
        if coord_space == "pixel":
            sx = float(nx) * (w / float(src_w)) if src_w != w else float(nx)
            sy = float(ny) * (h / float(src_h)) if src_h != h else float(ny)
            return max(0, min(w - 1, int(round(sx)))), max(0, min(h - 1, int(round(sy))))
        dx, dy = normalized_pointer_offset if verb not in _OVERLAY_VERBS else (0.0, 0.0)
        return _pixel(float(nx) + dx, w, coord_space), _pixel(float(ny) + dy, h, coord_space)

    if verb in _OVERLAY_VERBS:
        parts = [verb]
        if verb in ("pen", "marker"):
            parts.extend(f"{x} {y}" for x, y in (_px(*point) for point in args["points"]))
        if verb == "label":
            x, y = _px(args["x"], args["y"])
            parts.append(f"{x} {y}")
        if verb in ("caption", "label"):
            parts.append(json.dumps(args["text"], ensure_ascii=False))
        if "color" in args:
            parts.append(f"color={args['color']}")
        if "width" in args:
            parts.append(f"width={args['width']:g}")
        if verb == "label":
            parts.append("bg=on" if args.get("bg", True) else "bg=off")
        if "ttl" in args:
            parts.append(f"ttl={args['ttl']}")
        return " ".join(parts), None

    if verb == "move":
        px, py = _px(args["x"], args["y"])
        return f"move {px} {py}", {"x": px, "y": py, "display": display_id}
    if verb == "click":
        px, py = _px(args["x"], args["y"])
        btn = str(args.get("button", "left")).lower()
        line = f"click {px} {py}" if btn == "left" else f"click {px} {py} {btn}"
        return line, {"x": px, "y": py, "display": display_id}
    if verb == "double_click":
        px, py = _px(args["x"], args["y"])
        return f"double {px} {py}", {"x": px, "y": py, "display": display_id}
    if verb == "right_click":
        px, py = _px(args["x"], args["y"])
        return f"click {px} {py} right", {"x": px, "y": py, "display": display_id}
    if verb == "drag":
        x1, y1 = _px(args["x1"], args["y1"])
        x2, y2 = _px(args["x2"], args["y2"])
        return f"drag {x1} {y1} {x2} {y2}", {"x": x1, "y": y1, "display": display_id}
    if verb == "scroll":
        px, py = _px(args["x"], args["y"])
        dx = int(args.get("dx", 0))
        dy = int(args.get("dy", 0))
        return f"scroll {px} {py} {dx} {dy}", {"x": px, "y": py, "display": display_id}
    if verb == "click_element":
        elem_id = int(args.get("id", 0))
        if elem_id >= 1:
            return f"click_element {elem_id}", None
        return None, None
    if verb == "click_text":
        text = str(args.get("text", "")).strip()
        if text:
            return f"click_text {json.dumps(text, ensure_ascii=False)}", None
        return None, None
    if verb == "set_text":
        elem_id = int(args.get("id", 0))
        text = str(args.get("text", ""))
        if elem_id >= 1 and text:
            return f"set_text {elem_id} {json.dumps(text, ensure_ascii=False)}", None
        return None, None
    if verb == "type":
        text = str(args.get("text", ""))
        if not text:
            return None, None
        return f"type {json.dumps(text, ensure_ascii=False)}", None
    if verb in ("press", "hotkey"):
        keys = [str(k).strip().lower() for k in args.get("keys", []) if str(k).strip()]
        if not keys:
            return None, None
        return f"press {'+'.join(keys)}", None
    if verb == "wait":
        ms = max(0, min(10_000, int(args.get("ms", 200))))
        return f"wait {ms}", None
    if verb == "done":
        text = str(args.get("text", ""))
        return f"done {json.dumps(text, ensure_ascii=False)}", None
    if verb in ("open_app", "open_url", "say", "noop", "escalate"):
        return None, None
    return None, None


def _build_ink_stroke(
    cmd: ActionCommand,
    frame: ScreenFrame | None,
    coord_space: str,
    model_frame: ScreenFrame | None = None,
) -> tuple[list[list[float]], str, int, int]:
    """Build smoothed pixel-space polyline points and brush color for live desktop overlay ink."""
    fw = frame.width if frame and frame.width > 0 else 1470
    fh = frame.height if frame and frame.height > 0 else 956
    src_w = model_frame.width if model_frame and model_frame.width > 0 else fw
    src_h = model_frame.height if model_frame and model_frame.height > 0 else fh

    def _to_px(x: float, y: float) -> tuple[float, float]:
        if coord_space == "pixel":
            sx = float(x) * (fw / float(src_w)) if src_w != fw else float(x)
            sy = float(y) * (fh / float(src_h)) if src_h != fh else float(y)
            return (max(0.0, min(float(fw), sx)), max(0.0, min(float(fh), sy)))
        return (
            max(0.0, min(1000.0, float(x))) / 1000.0 * fw,
            max(0.0, min(1000.0, float(y))) / 1000.0 * fh,
        )

    v = cmd.verb.lower()
    a = cmd.args
    if v == "circle":
        cx, cy = _to_px(float(a["cx"]), float(a["cy"]))
        rx_pt, _ = _to_px(float(a["cx"]) + float(a["r"]), float(a["cy"]))
        r = max(2.0, abs(rx_pt - cx))
        segs = max(16, min(72, int(a.get("segments", 36))))
        pts = [[round(cx + r * math.cos(2.0 * math.pi * i / segs), 1), round(cy + r * math.sin(2.0 * math.pi * i / segs), 1)] for i in range(segs + 1)]
        return pts, "gold", fw, fh

    if v == "ellipse":
        cx, cy = _to_px(float(a["cx"]), float(a["cy"]))
        rx_pt, _ = _to_px(float(a["cx"]) + float(a["rx"]), float(a["cy"]))
        _, ry_pt = _to_px(float(a["cx"]), float(a["cy"]) + float(a["ry"]))
        rx, ry = max(2.0, abs(rx_pt - cx)), max(2.0, abs(ry_pt - cy))
        rad = math.radians(float(a.get("angle", 0.0)))
        ca, sa = math.cos(rad), math.sin(rad)
        segs = max(16, min(72, int(a.get("segments", 36))))
        pts = []
        for i in range(segs + 1):
            th = 2.0 * math.pi * i / segs
            lx, ly = rx * math.cos(th), ry * math.sin(th)
            pts.append([round(cx + lx * ca - ly * sa, 1), round(cy + lx * sa + ly * ca, 1)])
        col = "emerald" if (cy > fh * 0.56 and max(rx, ry) < min(fw, fh) * 0.11) else "rose"
        return pts, col, fw, fh

    if v == "stroke":
        raw_pts = [_to_px(float(p[0]), float(p[1])) for p in (a.get("points") or []) if len(p) >= 2]
        smooth = _catmull_rom_smooth(raw_pts)
        pts = [[round(px, 1), round(py, 1)] for px, py in smooth]
        if len(raw_pts) >= 2:
            dx = abs(raw_pts[-1][0] - raw_pts[0][0])
            dy = raw_pts[-1][1] - raw_pts[0][1]
            col = "emerald" if dy > max(40.0, dx * 1.1) else "sky"
        else:
            col = "sky"
        return pts, col, fw, fh

    return [], "sky", fw, fh


class _SkydiveWireExecutor:
    """ActionExecutor bridging `SkyDiveRuntime` fast-action stream to connected desktop client."""

    def __init__(self, session: "SkydiveAppSession") -> None:
        self._session = session
        self._local_macos = MacOSExecutor(coord_space=session.base_runtime.cfg.agent.coord_space)
        self._alt_executors: dict[tuple[str, str], ActionExecutor] = {}

    def _local_executor(self) -> ActionExecutor:
        target = self._session._resolved_target()
        if target == "macos":
            return self._local_macos
        cfg_a = self._session.runtime.cfg.agent
        key = (target, cfg_a.adb_serial)
        ex = self._alt_executors.get(key)
        if ex is None:
            ex = make_platform_executor(
                target=target,
                dry_run=False,
                coord_space=cfg_a.coord_space,
                adb_serial=cfg_a.adb_serial,
                adb_path=cfg_a.adb_path,
            )
            self._alt_executors[key] = ex
        return ex

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        t0 = time.perf_counter()
        verb = cmd.verb.lower()

        if verb in ("noop", "escalate"):
            return ActionResult(command=cmd, ok=True, elapsed_ms=0.0, simulated=(self._session.mode == "dry-run"))

        if verb in _OVERLAY_VERBS:
            use_frame = self._session.latest_app_frame or frame
            payload = _ink_payload(cmd, use_frame, self._session.runtime.cfg.agent.coord_space, model_frame=frame)
            await self._session.emit("ink.draw", **payload)
            if verb == "caption":
                self._session.append_task_note(cmd.args["text"])
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0, simulated=False)

        if verb == "say":
            text = str(cmd.args.get("text", "")).strip()
            if text:
                print(f"[SAY] {text}", flush=True)
                self._session.mark_fast_said()
                await self._session.emit("say", text=text)
                self._session.append_task_note(text)
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0, simulated=False)

        if verb == "open_app":
            app_name = str(cmd.args.get("text", "")).strip()
            print(f"[APP] open_app {app_name}", flush=True)
            await self._session.emit("say", text=f"Opening {app_name}")
            if self._session.mode == "dry-run":
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0, simulated=True)
            return await self._local_executor().execute(cmd, frame)

        if verb == "open_url":
            url = str(cmd.args.get("text", "")).strip()
            print(f"[URL] open_url {url}", flush=True)
            await self._session.emit("say", text=f"Opening {url[:60]}")
            if self._session.mode == "dry-run":
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0, simulated=True)
            return await self._local_executor().execute(cmd, frame)

        if verb in ("stroke", "circle", "ellipse", "mouse_down", "mouse_up"):
            is_android = self._session._resolved_target() == "android"
            use_frame = frame if is_android else (self._session.latest_app_frame or frame)
            if verb in ("stroke", "circle", "ellipse") and not is_android:
                pts, color, fw, fh = _build_ink_stroke(
                    cmd,
                    use_frame,
                    self._session.runtime.cfg.agent.coord_space,
                    model_frame=frame,
                )
                if len(pts) >= 2:
                    if (
                        self._session.runtime.cfg.agent.virtual_cursor
                        and "virtual_cursor" in self._session.client_capabilities
                    ):
                        end_pt = pts[-1]
                        await self._session.emit(
                            "cursor.move",
                            x=int(round(end_pt[0])),
                            y=int(round(end_pt[1])),
                            nx=round(min(1.0, max(0.0, float(end_pt[0]) / max(1.0, float(fw)))), 4),
                            ny=round(min(1.0, max(0.0, float(end_pt[1]) / max(1.0, float(fh)))), 4),
                            verb=verb,
                            display=self._session.display_id,
                        )
                    await self._session.emit(
                        "ink.draw",
                        shape="path",
                        color=color,
                        ttl_ms=14000,
                        params={"points": pts, "frame_w": fw, "frame_h": fh, "width": 4.8},
                    )
            if self._session.mode == "dry-run":
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0, simulated=True)
            exec_frame = frame or use_frame
            if (
                exec_frame is not None
                and exec_frame.bounds is None
                and use_frame is not None
                and use_frame.bounds is not None
            ):
                exec_frame = ScreenFrame(
                    jpeg_bytes=exec_frame.jpeg_bytes,
                    width=exec_frame.width,
                    height=exec_frame.height,
                    seq=exec_frame.seq,
                    ts=exec_frame.ts,
                    mime_type=exec_frame.mime_type,
                    bounds=use_frame.bounds,
                )
            return await self._local_executor().execute(cmd, exec_frame)

        if verb in ("click_element", "set_text") and "uia_direct" not in self._session.client_capabilities:
            use_frame = self._session.latest_app_frame or frame
            if self._session.mode == "dry-run":
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0, simulated=True)
            if (
                self._session._resolved_target() == "windows"
                and self._session.runtime.cfg.agent.virtual_cursor
                and "virtual_cursor" in self._session.client_capabilities
            ):
                try:
                    from ..actions.windows_uia import get_uia_snapshot_entry

                    snap = get_uia_snapshot_entry(int(cmd.args.get("id", 0)))
                    if snap is not None:
                        fw, fh = _frame_size(use_frame)
                        src_w, src_h = _frame_size(frame or use_frame)
                        raw_tx, raw_ty = float(snap["frame_cx"]), float(snap["frame_cy"])
                        nx = min(1.0, max(0.0, raw_tx / max(1.0, float(src_w))))
                        ny = min(1.0, max(0.0, raw_ty / max(1.0, float(src_h))))
                        tx = (
                            max(0, min(fw - 1, int(round(raw_tx * (fw / float(src_w))))))
                            if src_w != fw
                            else max(0, min(fw - 1, int(round(raw_tx))))
                        )
                        ty = (
                            max(0, min(fh - 1, int(round(raw_ty * (fh / float(src_h))))))
                            if src_h != fh
                            else max(0, min(fh - 1, int(round(raw_ty))))
                        )
                        await self._session.emit(
                            "cursor.move",
                            x=tx,
                            y=ty,
                            nx=round(nx, 4),
                            ny=round(ny, 4),
                            verb=verb,
                            display=self._session.display_id,
                        )
                except Exception:
                    pass
            return await self._local_executor().execute(cmd, frame or use_frame)

        target_kind = self._session._resolved_target()
        if (target_kind == "android" or self._session.latest_app_frame is None) and (
            verb == "done"
            or (
                self._session.mode != "dry-run"
                and verb in (
                    "move", "click", "double_click", "right_click", "drag", "scroll",
                    "type", "press", "hotkey", "wait",
                )
            )
        ):
            if frame and frame.width > 0 and frame.height > 0:
                if "x" in cmd.args and "y" in cmd.args:
                    await self._session.emit(
                        "touch.ripple",
                        nx=max(0.0, min(1.0, float(cmd.args["x"]) / frame.width)),
                        ny=max(0.0, min(1.0, float(cmd.args["y"]) / frame.height)),
                    )
                elif "x2" in cmd.args and "y2" in cmd.args:
                    await self._session.emit(
                        "touch.ripple",
                        nx=max(0.0, min(1.0, float(cmd.args["x2"]) / frame.width)),
                        ny=max(0.0, min(1.0, float(cmd.args["y2"]) / frame.height)),
                    )
            return await self._local_executor().execute(cmd, frame)

        use_frame = self._session.latest_app_frame or frame
        agent = self._session.runtime.cfg.agent
        wire_line, target = translate_command_to_skydive(
            cmd,
            use_frame,
            display_id=self._session.display_id,
            coord_space=agent.coord_space,
            model_frame=frame,
            normalized_pointer_offset=(agent.normalized_pointer_offset_x, agent.normalized_pointer_offset_y),
        )
        if wire_line is None:
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        cmd_id = self._session.next_cmd_id()
        await self._session.emit("computer.safety.started", cmd_id=cmd_id)
        await self._session.emit(
            "computer.safety.finished",
            cmd_id=cmd_id,
            outcome="allow",
            risk=0.05,
            reason="skydive-agent fast action",
        )
        await self._session.set_label("Working", detail="Action")

        item: dict[str, Any] = {
            "cmd_id": cmd_id,
            "line": wire_line,
            "seq": self._session.latest_app_seq,
            "frame_seq": self._session.latest_app_seq,
            "mode": self._session.mode,
        }
        if target is not None:
            item["target"] = target
            if (
                self._session.runtime.cfg.agent.virtual_cursor
                and "virtual_cursor" in self._session.client_capabilities
                and self._session._resolved_target() != "android"
            ):
                fw, fh = _frame_size(use_frame)
                tx = int(target.get("x", 0))
                ty = int(target.get("y", 0))
                await self._session.emit(
                    "cursor.move",
                    x=tx,
                    y=ty,
                    nx=round(min(1.0, max(0.0, float(tx) / max(1.0, float(fw)))), 4),
                    ny=round(min(1.0, max(0.0, float(ty) / max(1.0, float(fh)))), 4),
                    verb=verb,
                    display=self._session.display_id,
                )

        t_dispatch = time.perf_counter()
        reply = await self._session.request_cmd(cmd_id, item, timeout=30.0)
        ack_ms = round((time.perf_counter() - t_dispatch) * 1000.0, 1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ok = bool(reply and reply.get("ok") is True)
        err = None if ok else ((reply or {}).get("error") or "no acknowledgement")
        raw_exec_ms = (reply or {}).get("exec_ms")
        client_exec_ms = (
            round(float(raw_exec_ms), 1)
            if isinstance(raw_exec_ms, (int, float)) and not isinstance(raw_exec_ms, bool) and raw_exec_ms >= 0
            else None
        )
        raw_note = (reply or {}).get("note")
        client_note = str(raw_note).strip() if isinstance(raw_note, str) and raw_note.strip() else None
        log_metric = getattr(self._session, "_log_metric", None)
        if client_note:
            print(f"[OCR/CLICK] {cmd.verb} ({cmd_id}): {client_note}", flush=True)
            note_kind = (
                "ocr_click_text"
                if client_note.startswith("click_text:")
                else ("ocr_snap" if client_note.startswith("ocr_snap:") else "client_note")
            )
            if callable(log_metric):
                metric_fields: dict[str, Any] = {
                    "event": note_kind,
                    "cmd_id": cmd_id,
                    "verb": verb,
                    "wire_line": wire_line,
                    "note": client_note,
                    "ok": ok,
                    "exec_ms": client_exec_ms,
                    "frame_seq": self._session.latest_app_seq,
                }
                if m_shift := re.search(r"shift=([0-9.]+)px", client_note):
                    try:
                        metric_fields["shift_px"] = round(float(m_shift.group(1)), 1)
                    except ValueError:
                        pass
                log_metric("click_grounding", **metric_fields)
        elif not ok and isinstance(err, str) and (err.startswith("stale_frame:") or err.startswith("ocr_text_")):
            print(f"[CLICK GUARD] {cmd.verb} ({cmd_id}) blocked: {err}", flush=True)
            guard_kind = "stale_frame" if err.startswith("stale_frame:") else "ocr_text_miss"
            if callable(log_metric):
                log_metric(
                    "click_grounding",
                    event=guard_kind,
                    cmd_id=cmd_id,
                    verb=verb,
                    wire_line=wire_line,
                    error=err,
                    ok=False,
                    exec_ms=client_exec_ms,
                    frame_seq=self._session.latest_app_seq,
                )
        local_fb_ms: float | None = None

        if not ok and err in ("no_frame_mapping", "accessibility_not_granted") and self._session.mode != "dry-run":
            print(f"[EXEC] App returned {err} for `{cmd.raw}`; falling back to local executor", flush=True)
            t_fb0 = time.perf_counter()
            local_res = await self._local_executor().execute(cmd, frame)
            local_fb_ms = round((time.perf_counter() - t_fb0) * 1000.0, 1)
            ok = local_res.ok
            err = local_res.error
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw_ttft = getattr(self._session.runtime.llm, "last_ttft_ms", None)
        if raw_ttft is None and self._session._realtime is not None:
            raw_ttft = self._session._realtime.last_ttft_ms
        ttft_ms = (
            round(float(raw_ttft), 1)
            if isinstance(raw_ttft, (int, float)) and not isinstance(raw_ttft, bool) and raw_ttft > 0
            else None
        )
        asr_ms = self._session.consume_asr_elapsed_ms()
        net_ms = round(max(0.0, ack_ms - client_exec_ms), 1) if client_exec_ms is not None else None

        await self._session.emit(
            "clock.report",
            cmd_id=cmd_id,
            asr_ms=asr_ms,
            obs=None,
            net=net_ms,
            inf=ttft_ms,
            ack_ms=ack_ms,
            line=None,
            disp=ack_ms,
            app=client_exec_ms,
            fb=local_fb_ms,
        )
        return ActionResult(
            command=cmd,
            ok=ok,
            error=err,
            elapsed_ms=elapsed_ms,
            simulated=(self._session.mode == "dry-run"),
        )
