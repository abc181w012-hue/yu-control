"""Streaming line-by-line parser for computer-use commands (0..1000 normalized grid)."""
from __future__ import annotations

import json
import math
import re
import shlex
import sys

from ..types import ActionCommand

_STRING_VERBS = {"say", "reply", "answer", "popup", "speak", "type", "open_app", "open_url", "click_text", "done", "escalate", "plan"}
_PREFIX_RE = re.compile(r"^(?:[-*•>]+\s*|\d+[.)]\s+|`+)")
_SET_TEXT_RE = re.compile(r"^set_text\s+(?:id=)?#?(\d+)\s+(.+)$", re.IGNORECASE | re.DOTALL)
_CLICK_ELEMENT_RE = re.compile(r"^click_element\s+(?:id=)?#?(\d+)(?:\s+#.*|\s*)$", re.IGNORECASE)
_DSML_INVOKE_RE = re.compile(r'^<[｜|]DSML[｜|]\s*invoke\s+name=["\']([A-Za-z_]+)["\']\s*>?\s*')
_DSML_CLOSE_RE = re.compile(r"</?[｜|]DSML[｜|][^>]*>")


_OVERLAY_ALIASES = {
    "draw": "pen", "ink_pen": "pen", "line": "pen", "polyline": "pen", "curve": "pen",
    "highlight": "marker", "ink_marker": "marker",
    "annotate": "label", "subtitle": "caption",
    "clear_ink": "clear", "clear_overlay": "clear", "clear_draw": "clear",
}
_OVERLAY_OPTIONS = {
    "pen": {"color", "width", "ttl"},
    "marker": {"color", "width", "ttl"},
    "label": {"color", "bg", "ttl"},
    "caption": {"ttl"},
    "clear": set(),
}
_INK_COLORS = {
    "coral", "amber", "sky", "mint", "violet", "white", "ink",
    "red", "crimson", "maroon", "yellow", "blue", "green", "lime", "purple",
    "pink", "magenta", "orange", "peach", "gold", "emerald", "rose",
    "cyan", "teal", "indigo", "navy", "brown", "chocolate", "tan", "beige", "cream",
    "gray", "grey", "silver", "black",
}


def _clamp(raw: str) -> int:
    cleaned = raw.strip().strip("(),[]")
    return max(0, min(10_000, int(round(float(cleaned)))))


def _parse_xy(raw_x: str, raw_y: str) -> tuple[int, int]:
    sx = raw_x.strip().strip("(),[]")
    sy = raw_y.strip().strip("(),[]")
    fx, fy = float(sx), float(sy)
    # Handle 0..1 fractional coordinates if a model emits decimals like `0.52 0.38`
    if "." in sx and "." in sy and 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
        fx *= 1000.0
        fy *= 1000.0
    return max(0, min(10_000, int(round(fx)))), max(0, min(10_000, int(round(fy))))


def _clean_line(raw: str) -> str:
    s = raw.strip()
    if "<｜DSML｜" in s or "<|DSML|" in s:
        s = _DSML_INVOKE_RE.sub(r"\1 ", s)
        s = _DSML_CLOSE_RE.sub("", s).strip()
    for a, b in (("“", '"'), ("”", '"'), ("„", '"'), ("‘", "'"), ("’", "'")):
        s = s.replace(a, b)
    s = _PREFIX_RE.sub("", s).strip()
    while s.endswith("`"):
        s = s[:-1].strip()
    return s


def _unquote(s: str) -> str:
    t = s.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'"):
        inner = t[1:-1]
        return (
            inner.replace('\\"', '"')
            .replace("\\'", "'")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\\\", "\\")
        )
    return t


def _strip_inline_comment(body: str) -> str:
    """Strip trailing `# ...` comments outside quoted strings (preserving `#RRGGBB` hex colors)."""
    in_quote: str | None = None
    for idx, ch in enumerate(body):
        if in_quote:
            if ch == in_quote and (idx == 0 or body[idx - 1] != "\\"):
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "#" and (idx == 0 or body[idx - 1].isspace()):
            return body[:idx].rstrip()
    return body


def _parse_overlay_options(body: str, allowed: set[str]) -> tuple[str, dict] | None:
    """Peel trailing key=value overlay options from the right (stops at closing quotes)."""
    body = _strip_inline_comment(body)
    args: dict = {}
    while body and not body.endswith(('"', "'")):
        pieces = body.rsplit(None, 1)
        key, sep, value = pieces[-1].partition("=")
        key = key.lower()
        if not sep or key not in allowed:
            break
        if len(pieces) < 2 or key in args:
            return None
        body = pieces[0]
        if key == "color":
            if value.lower() in _INK_COLORS:
                value = value.lower()
            elif not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                return None
            args[key] = value
        elif key == "width":
            raw_w = value.lower().removesuffix("px")
            width = float(raw_w)
            if not math.isfinite(width) or width <= 0:
                return None
            args[key] = width
        elif key == "ttl":
            raw_t = value.lower().removesuffix("ms")
            ttl = int(round(float(raw_t)))
            if ttl < 0:
                return None
            args[key] = ttl
        elif key == "bg":
            if value.lower() not in ("on", "off"):
                return None
            args[key] = value.lower() == "on"
    return body, args


def _sample_overlay_shape(verb: str, body: str, line: str) -> ActionCommand | None:
    """If a model emits `circle`/`ellipse` WITH overlay options (`color=`/`width=`/`ttl=`),
    convert it into a smooth closed `pen`/`marker` overlay polyline so it renders on the
    transparent GPU canvas instead of dragging the OS mouse or getting dropped."""
    parsed = _parse_overlay_options(body, {"color", "width", "ttl"})
    if parsed is None:
        return None
    coord_body, opts = parsed
    if not opts:
        return None
    raw_tokens = [p for tok in coord_body.split() for p in re.split(r"[,;]+", tok) if p.strip().strip("()[]")]
    nums: list[str] = []
    for tok in raw_tokens:
        t = tok.strip().strip("()[]")
        if "=" in t:
            k, v = t.split("=", 1)
            if k.lower() in ("cx", "cy", "x", "y", "r", "rx", "ry", "angle", "deg", "segments", "segs"):
                t = v.strip().strip("()[]")
        if t:
            nums.append(t)
    if verb == "circle" and len(nums) >= 3:
        cx, cy = _parse_xy(nums[0], nums[1])
        r = max(2, min(2000, int(round(float(nums[2].strip("()[]"))))))
        segs = max(12, min(48, int(round(float(nums[3].strip("()[]")))))) if len(nums) >= 4 else 24
        pts = [
            [int(round(cx + r * math.cos(2.0 * math.pi * i / segs))), int(round(cy + r * math.sin(2.0 * math.pi * i / segs)))]
            for i in range(segs + 1)
        ]
    elif verb == "ellipse" and len(nums) >= 4:
        cx, cy = _parse_xy(nums[0], nums[1])
        rx = max(2, min(2000, int(round(float(nums[2].strip("()[]"))))))
        ry = max(2, min(2000, int(round(float(nums[3].strip("()[]"))))))
        angle = float(nums[4].strip("()[]")) if len(nums) >= 5 else 0.0
        segs = max(12, min(48, int(round(float(nums[5].strip("()[]")))))) if len(nums) >= 6 else 24
        rad = math.radians(angle)
        ca, sa = math.cos(rad), math.sin(rad)
        pts = []
        for i in range(segs + 1):
            theta = 2.0 * math.pi * i / segs
            lx, ly = rx * math.cos(theta), ry * math.sin(theta)
            pts.append([int(round(cx + lx * ca - ly * sa)), int(round(cy + lx * sa + ly * ca))])
    else:
        return None
    # Always render styled `circle`/`ellipse` on the opaque `pen` layer so they preserve exact
    # stroke draw order with `pen` lines (instead of getting demoted behind `pen` as translucent marker wash).
    opts["points"] = pts
    return ActionCommand(verb="pen", args=opts, raw=line)


def _parse_overlay(verb: str, body: str, line: str) -> ActionCommand | None:
    if verb == "clear":
        return ActionCommand(verb=verb, args={}, raw=line) if not body else None

    # Peel options from the right. Stop at the closing quote so even literal
    # "ttl=500" inside a subtitle survives, along with spaces and contractions.
    parsed = _parse_overlay_options(body, _OVERLAY_OPTIONS[verb])
    if parsed is None:
        return None
    body, args = parsed

    if verb in ("pen", "marker"):
        # Tolerate SVG path letters (`M 610 420 L 590 445`, `L590`), arrows (`->`), and tuple brackets
        cleaned_body = re.sub(r"->|→", " ", body)
        raw_tokens = [tok for tok in re.split(r"[\s,;，]+", cleaned_body) if tok]
        nums: list[str] = []
        for tok in raw_tokens:
            t = tok.strip("()[]")
            if not t or re.fullmatch(r"[MLQCSZHVmlqcszhv]", t):
                continue
            if re.fullmatch(r"[MLQCSmlqcs][+-]?\d+(?:\.\d+)?", t):
                t = t[1:]
            nums.append(t)
        if len(nums) < 4 or len(nums) % 2:
            return None
        args["points"] = [list(_parse_xy(x, y)) for x, y in zip(nums[::2], nums[1::2])]
    else:
        if verb == "label":
            x, y, body = re.split(r"[\s,;，]+", body, maxsplit=2)
            args["x"], args["y"] = _parse_xy(x, y)
            args.setdefault("bg", True)
        text = _unquote(body)
        if not text.strip():
            return None
        args["text"] = text
    return ActionCommand(verb=verb, args=args, raw=line)


def parse_action_line(raw_line: str) -> ActionCommand | None:
    line = _clean_line(raw_line)
    if not line or line.startswith("#") or line.startswith("```"):
        return None
    if line.startswith("{") and line.endswith("}"):
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and isinstance(obj.get("verb"), str):
                verb = obj["verb"].strip().lower()
                return ActionCommand(verb=verb, args={k: v for k, v in obj.items() if k != "verb"}, raw=line)
        except json.JSONDecodeError:
            pass

    # Handle string-argument verbs BEFORE shlex.split so contractions (It's) or unclosed quotes never drop replies!
    parts = line.split(None, 1)
    first_verb = parts[0].lower()
    overlay_verb = _OVERLAY_ALIASES.get(first_verb, first_verb)
    if overlay_verb in _OVERLAY_OPTIONS:
        try:
            return _parse_overlay(overlay_verb, parts[1] if len(parts) == 2 else "", line)
        except (ValueError, OverflowError):
            return None
    if first_verb in ("circle", "ellipse") and len(parts) == 2 and "=" in parts[1]:
        try:
            if (sampled := _sample_overlay_shape(first_verb, parts[1], line)) is not None:
                return sampled
        except (ValueError, OverflowError):
            return None
    if m_ce := _CLICK_ELEMENT_RE.match(line):
        elem_id = int(m_ce.group(1))
        if elem_id >= 1:
            return ActionCommand(verb="click_element", args={"id": elem_id}, raw=line)
        return None
    if m_st := _SET_TEXT_RE.match(line):
        elem_id = int(m_st.group(1))
        val_text = _unquote(m_st.group(2).strip())
        if elem_id >= 1 and val_text != "":
            return ActionCommand(verb="set_text", args={"id": elem_id, "text": val_text}, raw=line)
        return None
    if first_verb in _STRING_VERBS and len(parts) == 2:
        text = _unquote(parts[1])
        if text:
            if first_verb in ("say", "reply", "answer", "popup", "speak"):
                norm_verb = "say"
            elif first_verb in ("escalate", "plan"):
                norm_verb = "escalate"
            else:
                norm_verb = first_verb
            return ActionCommand(verb=norm_verb, args={"text": text}, raw=line)
        return None

    try:
        tokens = shlex.split(line)
    except ValueError:
        return None
    if not tokens:
        return None
    verb, rest = tokens[0].lower(), tokens[1:]
    try:
        if verb in ("move", "click", "double_click", "right_click") and len(rest) >= 2:
            x, y = _parse_xy(rest[0], rest[1])
            args = {"x": x, "y": y}
            if verb == "click" and len(rest) >= 3:
                args["button"] = rest[2].lower()
            return ActionCommand(verb=verb, args=args, raw=line)
        if verb == "drag" and len(rest) >= 4:
            x1, y1 = _parse_xy(rest[0], rest[1])
            x2, y2 = _parse_xy(rest[2], rest[3])
            return ActionCommand(
                verb="drag",
                args={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                raw=line,
            )
        if verb in ("stroke", "polyline", "path", "draw_path") and len(rest) >= 2:
            # Support `stroke x1 y1 x2 y2 ...` AND `stroke (x1,y1) (x2,y2) ...`
            nums: list[str] = []
            for tok in rest:
                for piece in re.split(r"[,;]+", tok):
                    p = piece.strip().strip("()[]")
                    if p:
                        nums.append(p)
            if len(nums) >= 4:
                pts: list[list[int]] = []
                for i in range(0, len(nums) - 1, 2):
                    px, py = _parse_xy(nums[i], nums[i + 1])
                    pts.append([px, py])
                if len(pts) >= 2:
                    return ActionCommand(verb="stroke", args={"points": pts}, raw=line)
        if verb == "circle" and len(rest) >= 1:
            nums = [p for tok in rest for p in re.split(r"[,;]+", tok) if p.strip().strip("()[]")]
            if len(nums) >= 3:
                cx, cy = _parse_xy(nums[0], nums[1])
                r = max(2, min(2000, int(round(float(nums[2].strip("()[]"))))))
                segs = max(12, min(72, int(round(float(nums[3].strip("()[]")))))) if len(nums) >= 4 else 36
                return ActionCommand(verb="circle", args={"cx": cx, "cy": cy, "r": r, "segments": segs}, raw=line)
        if verb == "ellipse" and len(rest) >= 1:
            nums = [p for tok in rest for p in re.split(r"[,;]+", tok) if p.strip().strip("()[]")]
            if len(nums) >= 4:
                cx, cy = _parse_xy(nums[0], nums[1])
                rx = max(2, min(2000, int(round(float(nums[2].strip("()[]"))))))
                ry = max(2, min(2000, int(round(float(nums[3].strip("()[]"))))))
                angle = float(nums[4].strip("()[]")) if len(nums) >= 5 else 0.0
                segs = max(12, min(72, int(round(float(nums[5].strip("()[]")))))) if len(nums) >= 6 else 36
                return ActionCommand(
                    verb="ellipse",
                    args={"cx": cx, "cy": cy, "rx": rx, "ry": ry, "angle": angle, "segments": segs},
                    raw=line,
                )
        if verb in ("mouse_down", "mouse_up") and len(rest) >= 2:
            x, y = _parse_xy(rest[0], rest[1])
            return ActionCommand(verb=verb, args={"x": x, "y": y}, raw=line)
        if verb == "scroll" and len(rest) >= 4:
            x, y = _parse_xy(rest[0], rest[1])
            return ActionCommand(
                verb="scroll",
                args={
                    "x": x,
                    "y": y,
                    "dx": int(round(float(rest[2].strip("(),[]")))),
                    "dy": int(round(float(rest[3].strip("(),[]")))),
                },
                raw=line,
            )
        if verb in ("press", "hotkey") and len(rest) >= 1:
            keys = [k.strip().lower() for k in rest[0].split("+") if k.strip()]
            return ActionCommand(verb=verb, args={"keys": keys}, raw=line)
        if verb == "wait" and len(rest) >= 1:
            return ActionCommand(verb="wait", args={"ms": max(0, min(10_000, int(round(float(rest[0])))))}, raw=line)
        if verb == "noop":
            return ActionCommand(verb="noop", args={}, raw=line)
        if verb == "look":
            return ActionCommand(verb="look", args={}, raw=line)
        if verb in ("escalate", "plan"):
            return ActionCommand(verb="escalate", args={"text": " ".join(rest).strip() or "hand off to slow planner"}, raw=line)
    except (ValueError, TypeError):
        return None
    return None


_DSML_BLOCK_INVOKE_RE = re.compile(
    r'<[｜|]DSML[｜|]\s*invoke\s+name=["\']([A-Za-z_]+)["\']\s*>(.*?)</[｜|]DSML[｜|]\s*invoke\s*>',
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r'<[｜|]DSML[｜|]\s*parameter\s+name=["\']([A-Za-z_]+)["\'][^>]*>(.*?)</[｜|]DSML[｜|]\s*parameter\s*>',
    re.DOTALL,
)


def _dsml_block_to_line(verb: str, inner: str) -> str | None:
    params = {k.strip().lower(): v.strip() for k, v in _DSML_PARAM_RE.findall(inner)}
    v = verb.strip().lower()
    if v in ("click", "double_click", "right_click", "move") and "x" in params and "y" in params:
        return f"{v} {params['x']} {params['y']}"
    if v == "click_element" and ("id" in params or "element" in params):
        return f"click_element {params.get('id') or params.get('element')}"
    if v == "set_text" and ("id" in params or "element" in params) and "text" in params:
        return f"set_text {params.get('id') or params.get('element')} {json.dumps(params['text'], ensure_ascii=False)}"
    if v == "drag" and all(k in params for k in ("x1", "y1", "x2", "y2")):
        return f"drag {params['x1']} {params['y1']} {params['x2']} {params['y2']}"
    if v == "scroll" and "x" in params and "y" in params:
        return f"scroll {params['x']} {params['y']} {params.get('dx', '0')} {params.get('dy', '0')}"
    if v in ("type", "say", "open_app", "open_url", "done", "escalate"):
        val = params.get("text") or params.get("url") or params.get("app") or params.get("message") or next(iter(params.values()), "")
        if val:
            return f"{v} {json.dumps(val, ensure_ascii=False)}"
    if v in ("press", "hotkey"):
        val = params.get("keys") or params.get("key") or next(iter(params.values()), "")
        if val:
            return f"{v} {val}"
    if v == "wait":
        val = params.get("ms") or params.get("duration") or next(iter(params.values()), "300")
        return f"wait {val}"
    if v == "clear":
        return "clear"
    return None


class LineActionParser:
    def __init__(self) -> None:
        self._buf = ""
        self._dsml_buf = ""

    def _consume_line(self, line: str) -> list[ActionCommand]:
        s = line.strip()
        if not s:
            return []
        if self._dsml_buf or ("DSML" in s and "<" in s and "invoke" in s and not parse_action_line(s)):
            self._dsml_buf += line + "\n"
            out: list[ActionCommand] = []
            while True:
                m = _DSML_BLOCK_INVOKE_RE.search(self._dsml_buf)
                if not m:
                    break
                synthesized = _dsml_block_to_line(m.group(1), m.group(2))
                if synthesized and (cmd := parse_action_line(synthesized)) is not None:
                    out.append(cmd)
                self._dsml_buf = self._dsml_buf[m.end() :]
            if "calls>" in s and "</" in s:
                self._dsml_buf = ""
            return out
        cmd = parse_action_line(line)
        return [cmd] if cmd is not None else []

    def feed(self, chunk: str) -> list[ActionCommand]:
        self._buf += chunk
        out: list[ActionCommand] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            out.extend(self._consume_line(line))
        return out

    def flush(self) -> list[ActionCommand]:
        out: list[ActionCommand] = []
        if self._buf.strip():
            out.extend(self._consume_line(self._buf))
            self._buf = ""
        if self._dsml_buf.strip():
            for m in _DSML_BLOCK_INVOKE_RE.finditer(self._dsml_buf):
                synthesized = _dsml_block_to_line(m.group(1), m.group(2))
                if synthesized and (cmd := parse_action_line(synthesized)) is not None:
                    out.append(cmd)
            self._dsml_buf = ""
        return out


_INSTANT_CLEAR_RE = re.compile(
    r"(?:请?(?:帮我)?(?:(?:清除|清空|清屏|擦掉|清掉|删掉)(?:一下)?(?:这朵花|这幅画|屏幕上的画|画笔|涂鸦|字幕|标注|画)|擦掉画)(?:一下)?"
    r"|(?:please\s+)?clear\s+(?:the\s+)?(?:ink|drawing|overlay|captions|flower))[\s。.!！]*",
    re.IGNORECASE,
)
_DESTRUCTIVE_PARTIAL_RE = re.compile(
    r"(?:删|清空|卸载|发送|发出|提交|付款|支付|关闭|退出|重启|关机|"
    r"\b(?:delete|remove|rm|send|submit|pay|purchase|close|quit|exit|kill|shutdown)\b)",
    re.IGNORECASE,
)
_OPEN_VERB_RE = re.compile(
    r"(?:打开|启动|切到|切换|进入|回到|进一下|开一下|\b(?:open|launch|start|go to|visit|switch to)\b)",
    re.IGNORECASE,
)
_INSTANT_SITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:bilibili|b站|哔哩哔哩|beli\s*beli)", re.IGNORECASE), "https://www.bilibili.com"),
    (re.compile(r"\bgithub\b", re.IGNORECASE), "https://github.com"),
    (re.compile(r"\barxiv\b", re.IGNORECASE), "https://arxiv.org"),
    (re.compile(r"(?:\byoutube\b|油管)", re.IGNORECASE), "https://www.youtube.com"),
    (re.compile(r"(?:\bgoogle\b|谷歌搜索)", re.IGNORECASE), "https://www.google.com"),
    (re.compile(r"(?:百度|\bbaidu\b)", re.IGNORECASE), "https://www.baidu.com"),
)
# Zero-LLM speculative app launch: one independent keyword table per device target.
# Each table lists only apps that the target's executor can actually open (see
# WINDOWS_APP_ALIASES / LINUX_APP_ALIASES / ANDROID_APP_PACKAGES), checked in order.
# Edit a platform's table freely without affecting the others.
_INSTANT_APP_KEYWORDS: dict[str, tuple[tuple[str, str], ...]] = {
    "macos": (
        (r"(?:vs\s*code|visual\s*studio\s*code)", "Visual Studio Code"),
        (r"(?:谷歌浏览器|浏览器|\bchrome\b)", "Google Chrome"),
        (r"\bsafari\b", "Safari"),
        (r"(?:终端|\bterminal\b)", "Terminal"),
        (r"(?:备忘录|\bnotes\b)", "Notes"),
        (r"(?:计算器|\bcalculator\b)", "Calculator"),
        (r"(?:微信|\bwechat\b)", "WeChat"),
        (r"(?:飞书|\blark\b|\bfeishu\b)", "Lark"),
        (r"(?:无边记|画板|白板|\bfreeform\b)", "Freeform"),
        (r"(?:访达|\bfinder\b)", "Finder"),
        (r"(?:系统设置|\bsettings\b)", "System Settings"),
        (r"(?:邮件|\bmail\b)", "Mail"),
        (r"(?:日历|\bcalendar\b)", "Calendar"),
    ),
    "windows": (
        (r"(?:vs\s*code|visual\s*studio\s*code)", "Visual Studio Code"),
        (r"(?:谷歌浏览器|浏览器|\bchrome\b)", "Google Chrome"),
        (r"(?:\bedge\b|微软浏览器)", "Microsoft Edge"),
        (r"(?:wps(?:\s*office)?)", "WPS Office"),
        (r"(?:\bword\b|文档编辑器)", "Word"),
        (r"(?:\bexcel\b|表格)", "Excel"),
        (r"(?:\bpowerpoint\b|\bppt\b|演示文稿)", "PowerPoint"),
        (r"(?:终端|\bterminal\b|命令行|\bcmd\b|powershell)", "Terminal"),
        (r"(?:记事本|备忘录|\bnotepad\b|\bnotes\b)", "Notepad"),
        (r"(?:计算器|\bcalculator\b)", "Calculator"),
        (r"(?:微信|\bwechat\b)", "WeChat"),
        (r"(?:(?<![a-z])qq(?![a-z]|音乐))", "QQ"),
        (r"(?:钉钉|\bdingtalk\b)", "DingTalk"),
        (r"(?:飞书|\blark\b|\bfeishu\b)", "Lark"),
        (r"(?:剪映|\bcapcut\b|\bjianying\b)", "剪映专业版"),
        (r"(?:网易云音乐|网易云)", "网易云音乐"),
        (r"(?:画板|白板|画图|\bmspaint\b|\bpaint\b)", "Paint"),
        (r"(?:资源管理器|文件管理器|访达|\bfinder\b|\bexplorer\b)", "Explorer"),
        (r"(?:任务管理器|task\s*manager)", "Task Manager"),
        (r"(?:系统设置|设置|\bsettings\b)", "Settings"),
    ),
    "linux": (
        (r"(?:vs\s*code|visual\s*studio\s*code)", "Visual Studio Code"),
        (r"(?:谷歌浏览器|浏览器|\bchrome\b)", "Google Chrome"),
        (r"(?:终端|\bterminal\b)", "Terminal"),
        (r"(?:计算器|\bcalculator\b)", "Calculator"),
        (r"(?:微信|\bwechat\b)", "WeChat"),
        (r"(?:飞书|\blark\b|\bfeishu\b)", "Lark"),
        (r"(?:访达|\bfinder\b)", "Files"),
        (r"(?:系统设置|\bsettings\b)", "Settings"),
    ),
    "android": (
        (r"(?:谷歌浏览器|浏览器|\bchrome\b)", "Google Chrome"),
        (r"(?:计算器|\bcalculator\b)", "Calculator"),
        (r"(?:微信|\bwechat\b)", "WeChat"),
        (r"(?:飞书|\blark\b|\bfeishu\b)", "Lark"),
        (r"(?:系统设置|\bsettings\b)", "Settings"),
        (r"(?:日历|\bcalendar\b)", "Calendar"),
        (r"(?<![a-z])qq(?![a-z]|音乐)", "QQ"),
        (r"(?:淘宝|\btaobao\b)", "Taobao"),
        (r"京东", "JD"),
        (r"(?:美团|\bmeituan\b)", "Meituan"),
        (r"(?:抖音|\bdouyin\b)", "Douyin"),
        (r"快手", "快手"),
        (r"(?:小红书|\brednote\b)", "RedNote"),
        (r"(?:高德地图|高德|\bamap\b)", "Amap"),
        (r"(?:钉钉|\bdingtalk\b)", "DingTalk"),
        (r"网易云音乐", "网易云音乐"),
    ),
}
_INSTANT_APPS_BY_TARGET: dict[str, tuple[tuple[re.Pattern[str], str], ...]] = {
    target: tuple((re.compile(pattern, re.IGNORECASE), app) for pattern, app in table)
    for target, table in _INSTANT_APP_KEYWORDS.items()
}


def _resolve_instant_target(target: str | None) -> str:
    if target is None:
        return "macos"
    t = target.strip().lower()
    if t in ("android", "phone", "mobile", "adb"):
        return "android"
    if t in ("windows", "win", "win32"):
        return "windows"
    if t in ("linux", "x11", "wayland", "ubuntu"):
        return "linux"
    if t in ("macos", "mac", "darwin"):
        return "macos"
    if sys.platform == "win32":
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    return "macos"


def match_instant_clear(text: str) -> ActionCommand | None:
    """Match only a standalone request to clear the overlay, never a general erase request."""
    if _INSTANT_CLEAR_RE.fullmatch(text.strip()):
        return ActionCommand(verb="clear", args={}, raw="clear")
    return None


def match_instant_partial_prep(partial_text: str, *, target: str | None = None) -> ActionCommand | None:
    """Zero-LLM overlay clear or speculative reversible app/site/media/scroll action mid-sentence."""
    text = (partial_text or "").strip()
    if clear := match_instant_clear(text):
        return clear
    if not text or _DESTRUCTIVE_PARTIAL_RE.search(text):
        return None
    target_norm = _resolve_instant_target(target)
    if _OPEN_VERB_RE.search(text):
        for pat, url in _INSTANT_SITES:
            if pat.search(text):
                return ActionCommand(verb="open_url", args={"text": url}, raw=f'open_url "{url}"')
        for pat, app in _INSTANT_APPS_BY_TARGET[target_norm]:
            if pat.search(text):
                return ActionCommand(verb="open_app", args={"text": app}, raw=f'open_app "{app}"')
    # Mid-sentence reversible instant controls (speech-before-action-end overlap)
    core = _FAST_LANE_PREFIX_RE.sub("", text)
    core = _FAST_LANE_SUFFIX_RE.sub("", core).strip()
    if core and not _FAST_LANE_QUESTION_RE.search(text):
        for pat, key_spec, win_only in _FAST_LANE_KEY_RULES:
            if win_only and target_norm != "windows":
                continue
            if key_spec in ("volume_mute", "volume_up", "volume_down", "media_play_pause", "media_next", "media_prev", "pagedown", "pageup", "win+d"):
                if pat.fullmatch(core):
                    return _make_fast_key_cmd(key_spec, target_norm=target_norm)
    return None


_FAST_LANE_COMPOUND_RE = re.compile(
    r"(?:然后|接着|之后|再|并且|顺便|并|帮我查|(?<!谷歌)搜索|搜一下|查一下|输入|写入|写|计算(?!器)|算一下|算出|"
    r"发送|发给|点击|点一下|选择|勾选|提交|填写|清空|删掉|删除|撤回消息|"
    r"and\s+then|\bthen\b|after\s+that|search\s+for|\btype\b|\bclick\b|\bcalculate\b|\bwrite\b)",
    re.IGNORECASE,
)
_FAST_LANE_QUESTION_RE = re.compile(r"(?:怎么|为什么|是什么|能不能|可以吗|吗[?？]?$|[?？]$)")
_FAST_LANE_PREFIX_RE = re.compile(
    r"^(?:(?:鱼鱼|小鱼|助手|hi|hey|请|帮我|帮忙|麻烦|可以|把|帮|先)[,，、\s]*)*",
    re.IGNORECASE,
)
_FAST_LANE_SUFFIX_RE = re.compile(r"(?:一下|吧|哦|呀|呢|啦|好了|窗口|页面|软件|应用|please)?[\s。.!！~～]*$", re.IGNORECASE)


def _make_fast_key_cmd(spec: str, *, target_norm: str) -> ActionCommand:
    if "+" in spec:
        keys = [k.strip().lower() for k in spec.split("+") if k.strip()]
        if target_norm == "macos":
            keys = ["cmd" if k == "ctrl" else k for k in keys]
        raw = f"hotkey {'+'.join(keys)}"
        return ActionCommand(verb="hotkey", args={"keys": keys}, raw=raw)
    k = spec.strip().lower()
    return ActionCommand(verb="press", args={"keys": [k]}, raw=f"press {k}")


_FAST_LANE_KEY_RULES: tuple[tuple[re.Pattern[str], str, bool], ...] = (
    # (fullmatch regex on stripped core phrase, key spec, windows_only)
    (re.compile(r"^(?:静音|取消静音|声音静音|开静音|关静音|mute|unmute)$", re.I), "volume_mute", False),
    (re.compile(r"^(?:音量调大|调大音量|声音调大|调大声音|音量大一点|大声一点|大声点|声音大一点|加大音量|提高音量|volume\s+up|louder)$", re.I), "volume_up", False),
    (re.compile(r"^(?:音量调小|调小音量|声音调小|调小声音|音量小一点|小声一点|小声点|声音小一点|减小音量|降低音量|volume\s+down|quieter)$", re.I), "volume_down", False),
    (re.compile(r"^(?:暂停播放|继续播放|播放暂停|暂停音乐|继续播|暂停视频|继续播放视频|play\s*pause|pause\s+music|resume\s+music)$", re.I), "media_play_pause", False),
    (re.compile(r"^(?:下一首|下一曲|切歌|切下一首|next\s+track|next\s+song)$", re.I), "media_next", False),
    (re.compile(r"^(?:上一首|上一曲|上一首歌|previous\s+track|prev\s+song)$", re.I), "media_prev", False),
    (re.compile(r"^(?:复制|copy)$", re.I), "ctrl+c", False),
    (re.compile(r"^(?:粘贴|paste)$", re.I), "ctrl+v", False),
    (re.compile(r"^(?:撤销|撤回上一步|undo)$", re.I), "ctrl+z", False),
    (re.compile(r"^(?:重做|恢复撤销|redo)$", re.I), "ctrl+y", False),
    (re.compile(r"^(?:保存|保存文件|save|save\s+file)$", re.I), "ctrl+s", False),
    (re.compile(r"^(?:全选|全部选中|select\s+all)$", re.I), "ctrl+a", False),
    (re.compile(r"^(?:刷新|refresh|reload)$", re.I), "f5", False),
    (re.compile(r"^(?:关闭当前标签页|关闭标签页|关掉标签页|关标签页|close\s+tab)$", re.I), "ctrl+w", False),
    (re.compile(r"^(?:恢复关闭的标签页|重新打开标签页|reopen\s+tab)$", re.I), "ctrl+shift+t", False),
    (re.compile(r"^(?:切换窗口|切到上一个窗口|switch\s+window|alt\s+tab)$", re.I), "alt+tab", False),
    (re.compile(r"^(?:回到桌面|显示桌面|返回桌面|show\s+desktop)$", re.I), "win+d", True),
    (re.compile(r"^(?:截个图|系统截图|打开截图|截图工具|snip\s+screenshot)$", re.I), "win+shift+s", True),
    (re.compile(r"^(?:往下滑|向下滑|往下滚|向下滚|往下翻|向下翻|下一页|scroll\s+down|page\s+down)$", re.I), "pagedown", False),
    (re.compile(r"^(?:往上滑|向上滑|往上滚|向上滚|往上翻|向上翻|上一页|scroll\s+up|page\s+up)$", re.I), "pageup", False),
    (re.compile(r"^(?:回到顶部|翻到顶部|最上面|scroll\s+to\s+top)$", re.I), "ctrl+home", False),
    (re.compile(r"^(?:翻到底部|滑到底部|最下面|scroll\s+to\s+bottom)$", re.I), "ctrl+end", False),
)


_FAST_LANE_GREET_RE = re.compile(
    r"^(?:你好|您好|哈喽|hello|hi|hey\s*siri|yeah\s*siri|在吗|鱼鱼|小鱼|鱼鱼在吗|你在吗)$",
    re.IGNORECASE,
)
_FAST_LANE_WHO_RE = re.compile(
    r"^(?:你是谁|你叫什么|你叫什么名字|介绍一下你自己|who\s+are\s+you)$",
    re.IGNORECASE,
)


_FAST_LANE_SWITCH_PREV_RE = re.compile(
    r"^(?:切到|切换到|切回|回到|返回)(?:刚才那个|刚才的|上一个|刚刚那个|之前的)(?:窗口|界面|页面|应用)?$",
    re.IGNORECASE,
)
_FAST_LANE_SWITCH_TO_RE = re.compile(
    r"^(?:切到|切换到|切回|转到|跳到|switch\s+to)\s*(.+)$",
    re.IGNORECASE,
)
_FAST_LANE_RECENT_PROJECT_RE = re.compile(
    r"^(?:打开|继续|接着做|回到)(?:我)?(?:刚才做的那个|最近编辑的|最近打开的|最近的|刚才那个|刚才的)(?:项目|工程|工作区|文档)$",
    re.IGNORECASE,
)


def match_local_fast_lane(text: str, *, target: str | None = None) -> list[ActionCommand] | None:
    """Zero-LLM deterministic fast-lane for unambiguous standalone desktop commands.

    Strictly rejects compound/multi-step instructions, questions, and long requests so complex
    tasks always route through the Vision LLM without false interception.
    """
    raw = (text or "").strip()
    if not raw or len(raw) > 36:
        return None
    if clear := match_instant_clear(raw):
        return [clear]

    stripped_punct = raw.strip("。，！？,.!?…~～、 \t\r\n")
    if _FAST_LANE_GREET_RE.fullmatch(stripped_punct):
        reply = "主人好呀，鱼鱼在呢，直接说要我干什么就行。"
        return [ActionCommand(verb="say", args={"text": reply}, raw=f'say "{reply}"')]
    if _FAST_LANE_WHO_RE.fullmatch(stripped_punct):
        reply = "我是鱼鱼，你的桌面实时语音助手，可以直接帮你操作电脑和回答问题。"
        return [ActionCommand(verb="say", args={"text": reply}, raw=f'say "{reply}"')]

    if _FAST_LANE_QUESTION_RE.search(raw) or _FAST_LANE_COMPOUND_RE.search(raw):
        return None

    target_norm = _resolve_instant_target(target)
    core = _FAST_LANE_PREFIX_RE.sub("", raw)
    core = _FAST_LANE_SUFFIX_RE.sub("", core).strip()
    if not core:
        return None

    for pat, key_spec, win_only in _FAST_LANE_KEY_RULES:
        if win_only and target_norm != "windows":
            continue
        if pat.fullmatch(core):
            if target_norm == "macos" and key_spec == "f5":
                return [_make_fast_key_cmd("cmd+r", target_norm=target_norm)]
            return [_make_fast_key_cmd(key_spec, target_norm=target_norm)]

    # Deterministic local window switch (0-LLM, Win32 Z-order + foreground verification)
    if target_norm == "windows":
        if _FAST_LANE_SWITCH_PREV_RE.fullmatch(core):
            return [ActionCommand(verb="switch_window", args={"target": "__prev__"}, raw='switch_window "__prev__"')]
        if _FAST_LANE_RECENT_PROJECT_RE.fullmatch(core):
            return [ActionCommand(verb="open_recent_project", args={"query": "__latest__"}, raw='open_recent_project "__latest__"')]
        m_sw = _FAST_LANE_SWITCH_TO_RE.fullmatch(core)
        if m_sw:
            win_target = _FAST_LANE_SUFFIX_RE.sub("", m_sw.group(1).strip()).strip()
            if win_target and len(win_target) <= 24:
                return [ActionCommand(verb="switch_window", args={"target": win_target}, raw=f'switch_window "{win_target}"')]

    # Standalone open app / open site (must leave zero residual text after verb + target)
    if not _DESTRUCTIVE_PARTIAL_RE.search(core):
        m_open = _OPEN_VERB_RE.match(core)
        if m_open:
            rest = core[m_open.end() :].strip()
            rest = _FAST_LANE_SUFFIX_RE.sub("", rest).strip()
            if rest:
                for pat, url in _INSTANT_SITES:
                    m_site = pat.fullmatch(rest)
                    if m_site:
                        return [ActionCommand(verb="open_url", args={"text": url}, raw=f'open_url "{url}"')]
                for pat, app in _INSTANT_APPS_BY_TARGET[target_norm]:
                    m_app = pat.fullmatch(rest)
                    if m_app:
                        return [ActionCommand(verb="open_app", args={"text": app}, raw=f'open_app "{app}"')]
    return None
