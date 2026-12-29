"""Small Win32 input helpers for real mouse/keyboard actions during data collection."""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

user32 = ctypes.windll.user32
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

ULONG_PTR = ctypes.c_size_t
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_WHEEL = 0x0800


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG), ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("data",)
    _fields_ = [("type", wintypes.DWORD), ("data", INPUTUNION)]


def _send(*inputs: INPUT) -> None:
    arr = (INPUT * len(inputs))(*inputs)
    sent = user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
    if sent != len(inputs):
        raise OSError(f"SendInput sent {sent}/{len(inputs)} events, GetLastError={ctypes.get_last_error()}")


def _mouse_input(flags: int, data: int = 0, dx: int = 0, dy: int = 0) -> INPUT:
    item = INPUT(type=INPUT_MOUSE)
    item.mi = MOUSEINPUT(int(dx), int(dy), ctypes.c_uint32(data).value, flags, 0, 0)
    return item


def _key_input(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    item = INPUT(type=INPUT_KEYBOARD)
    item.ki = KEYBDINPUT(vk, scan, flags, 0, 0)
    return item


VK = {
    "ENTER": 0x0D, "RETURN": 0x0D, "TAB": 0x09, "ESC": 0x1B, "ESCAPE": 0x1B,
    "BACKSPACE": 0x08, "DELETE": 0x2E, "DEL": 0x2E, "SPACE": 0x20,
    "LEFT": 0x25, "UP": 0x26, "RIGHT": 0x27, "DOWN": 0x28, "HOME": 0x24, "END": 0x23,
    "PAGEUP": 0x21, "PAGEDOWN": 0x22, "CTRL": 0x11, "CONTROL": 0x11, "SHIFT": 0x10,
    "ALT": 0x12, "WIN": 0x5B, "LWIN": 0x5B, "CAPSLOCK": 0x14,
    "F1": 0x70, "F2": 0x71, "F3": 0x72, "F4": 0x73, "F5": 0x74, "F6": 0x75,
    "A": 0x41, "B": 0x42, "C": 0x43, "D": 0x44, "E": 0x45, "F": 0x46, "G": 0x47,
    "H": 0x48, "I": 0x49, "J": 0x4A, "K": 0x4B, "L": 0x4C, "M": 0x4D, "N": 0x4E,
    "O": 0x4F, "P": 0x50, "Q": 0x51, "R": 0x52, "S": 0x53, "T": 0x54, "U": 0x55,
    "V": 0x56, "W": 0x57, "X": 0x58, "Y": 0x59, "Z": 0x5A,
    "0": 0x30, "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34, "5": 0x35, "6": 0x36,
    "7": 0x37, "8": 0x38, "9": 0x39,
}


def _vk(name: str) -> int:
    key = name.strip().upper()
    if key in VK:
        return VK[key]
    if len(key) == 1:
        return ord(key)
    raise ValueError(f"unknown key {name!r}")


def move_to(x: int, y: int) -> None:
    if not user32.SetCursorPos(int(x), int(y)):
        raise OSError("SetCursorPos failed")
    time.sleep(0.04)


def click(x: int, y: int, button: str = "left", count: int = 1) -> None:
    move_to(x, y)
    down, up = {
        "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
    }[button]
    for _ in range(count):
        # Real clicks hold the button briefly; a zero-length down+up batch left
        # Paint's pointer state such that the following drag was only a preview.
        _send(_mouse_input(down))
        time.sleep(0.07)
        _send(_mouse_input(up))
        time.sleep(0.08)


def drag(points: list[tuple[int, int]], button: str = "left", pause_s: float = 0.025) -> None:
    """Drag with real absolute mouse-move events while the button is held.

    SetCursorPos and relative moves produced only a transient preview in Paint.
    Normalized SENDINPUT MOVE|ABSOLUTE events with a short hold before moving and
    before releasing are what commit an actual brush stroke.
    """
    if len(points) < 2:
        raise ValueError("drag needs at least two points")
    down, up = {
        "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    }[button]
    move_to(*points[0])
    time.sleep(0.32)
    _send(_mouse_input(down))
    try:
        time.sleep(0.15)
        screen_w = int(user32.GetSystemMetrics(0))
        screen_h = int(user32.GetSystemMetrics(1))
        cur_x, cur_y = int(points[0][0]), int(points[0][1])
        for x, y in points[1:]:
            total_dx, total_dy = int(x) - cur_x, int(y) - cur_y
            pieces = max(1, (max(abs(total_dx), abs(total_dy)) + 7) // 8)
            for k in range(1, pieces + 1):
                ix = round(cur_x + total_dx * k / pieces)
                iy = round(cur_y + total_dy * k / pieces)
                nx = round(ix * 65535 / (screen_w - 1))
                ny = round(iy * 65535 / (screen_h - 1))
                _send(_mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, dx=nx, dy=ny))
                time.sleep(pause_s)
            cur_x, cur_y = int(x), int(y)
        time.sleep(0.20)
    finally:
        _send(_mouse_input(up))
    time.sleep(0.10)


def scroll(x: int, y: int, wheel_notches: int) -> None:
    """Positive scrolls up (Windows wheel convention), negative scrolls down."""
    move_to(x, y)
    _send(_mouse_input(MOUSEEVENTF_WHEEL, int(wheel_notches * 120)))
    time.sleep(0.05)


def key_down(name: str) -> None:
    _send(_key_input(vk=_vk(name)))


def key_up(name: str) -> None:
    _send(_key_input(vk=_vk(name), flags=KEYEVENTF_KEYUP))


def press_key(name: str) -> None:
    _send(_key_input(vk=_vk(name)), _key_input(vk=_vk(name), flags=KEYEVENTF_KEYUP))


def hotkey(*keys: str) -> None:
    if not keys:
        return
    vks = [_vk(k) for k in keys]
    for vk in vks:
        _send(_key_input(vk=vk))
    time.sleep(0.03)
    for vk in reversed(vks):
        _send(_key_input(vk=vk, flags=KEYEVENTF_KEYUP))


def type_text(text: str) -> None:
    """Send literal Unicode characters through KEYEVENTF_UNICODE (not clipboard paste)."""
    for ch in text:
        if ch == "\n":
            press_key("ENTER")
            continue
        if ch == "\r":
            continue
        if ch == "\t":
            press_key("TAB")
            continue
        utf16 = ch.encode("utf-16-le")
        for i in range(0, len(utf16), 2):
            unit = int.from_bytes(utf16[i:i + 2], "little")
            _send(_key_input(scan=unit, flags=KEYEVENTF_UNICODE))
            _send(_key_input(scan=unit, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
        time.sleep(0.008)


def cursor_pos() -> tuple[int, int]:
    point = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(point))
    return point.x, point.y


def foreground_hwnd() -> int:
    return int(user32.GetForegroundWindow())


def bring_to_front(hwnd: int, *, maximize: bool = False) -> None:
    user32.ShowWindow(int(hwnd), 3 if maximize else 9)
    time.sleep(0.15)
    user32.SetForegroundWindow(int(hwnd))
    time.sleep(0.2)
