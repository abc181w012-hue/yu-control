use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, GlobalFree, HANDLE, HGLOBAL, HWND, POINT};
use windows::Win32::Security::{
    GetSidSubAuthority, GetSidSubAuthorityCount, GetTokenInformation, TokenIntegrityLevel,
    TOKEN_MANDATORY_LABEL, TOKEN_QUERY,
};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, GetClipboardData, OpenClipboard, SetClipboardData,
};
use windows::Win32::System::Memory::{
    GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, OpenProcess, OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION,
};

const CF_UNICODETEXT: u32 = 13;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE,
    KEYBDINPUT, KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MAPVK_VK_TO_VSC,
    MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEINPUT, VIRTUAL_KEY,
};
use windows::Win32::UI::Shell::IsUserAnAdmin;
use windows::Win32::UI::WindowsAndMessaging::{
    GetCursorPos, GetForegroundWindow, GetWindowThreadProcessId, WindowFromPoint, WHEEL_DELTA,
};

use crate::win32_island::virtual_screen_physical_bounds;

const SYNTHETIC_TAG: usize = 0x534B_5944;
const CLICK_HOLD_MS: u64 = 18;
const CLICK_STAY_MS: u64 = 20;
const RIGHT_CLICK_STAY_MS: u64 = 40;

/// Strict desktop input state machine (YU-PERF-3.1 Gate 1 v1.2).
/// Starts in `Unknown` (3) on process startup/restart/reconnect — never assumes `Clean`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum InputState {
    Clean = 0,
    Injecting = 1,
    Releasing = 2,
    Unknown = 3,
}

#[allow(dead_code)]
impl InputState {
    pub fn as_str(self) -> &'static str {
        match self {
            InputState::Clean => "Clean",
            InputState::Injecting => "Injecting",
            InputState::Releasing => "Releasing",
            InputState::Unknown => "Unknown",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            0 => InputState::Clean,
            1 => InputState::Injecting,
            2 => InputState::Releasing,
            _ => InputState::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseBtn {
    Left,
    Right,
    Middle,
}

impl MouseBtn {
    pub fn vk(self) -> u16 {
        match self {
            MouseBtn::Left => 0x01,
            MouseBtn::Right => 0x02,
            MouseBtn::Middle => 0x04,
        }
    }

    fn up_flag(self) -> windows::Win32::UI::Input::KeyboardAndMouse::MOUSE_EVENT_FLAGS {
        match self {
            MouseBtn::Left => MOUSEEVENTF_LEFTUP,
            MouseBtn::Right => MOUSEEVENTF_RIGHTUP,
            MouseBtn::Middle => MOUSEEVENTF_MIDDLEUP,
        }
    }
}

/// Ledger tracking every injected key-down and mouse-button-down until verified released.
#[derive(Debug, Default)]
pub struct InputLedger {
    pub pressed_keys: HashSet<u16>,
    pub pressed_mouse: HashSet<MouseBtn>,
    pub last_inject_error: bool,
}

impl InputLedger {
    pub fn record_key_down(&mut self, vk: u16) {
        if vk != 0 {
            self.pressed_keys.insert(vk);
        }
    }

    pub fn record_key_up(&mut self, vk: u16) {
        self.pressed_keys.remove(&vk);
    }

    pub fn record_mouse_down(&mut self, btn: MouseBtn) {
        self.pressed_mouse.insert(btn);
    }

    pub fn record_mouse_up(&mut self, btn: MouseBtn) {
        self.pressed_mouse.remove(&btn);
    }

    pub fn is_empty(&self) -> bool {
        self.pressed_keys.is_empty() && self.pressed_mouse.is_empty()
    }
}

const BASE_MODIFIER_VKS: [u16; 8] = [0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x5B, 0x5C];

static AI_INJECTING: AtomicBool = AtomicBool::new(false);
static INPUT_STATE: AtomicU8 = AtomicU8::new(InputState::Unknown as u8);
static LAST_USER_MOVE_MS: AtomicU64 = AtomicU64::new(0);
static INPUT_EPOCH: OnceLock<Instant> = OnceLock::new();
static INPUT_LEDGER: OnceLock<Mutex<InputLedger>> = OnceLock::new();
static SYNC_INPUT_MUTEX: OnceLock<Mutex<()>> = OnceLock::new();

fn global_ledger() -> &'static Mutex<InputLedger> {
    INPUT_LEDGER.get_or_init(|| Mutex::new(InputLedger::default()))
}

pub fn global_sync_input_mutex() -> &'static Mutex<()> {
    SYNC_INPUT_MUTEX.get_or_init(|| Mutex::new(()))
}

pub fn current_input_state() -> InputState {
    InputState::from_u8(INPUT_STATE.load(Ordering::Acquire))
}

fn set_input_state(st: InputState) {
    INPUT_STATE.store(st as u8, Ordering::Release);
}

/// Strictly inspects ONLY bit 15 (`0x8000`) of `GetAsyncKeyState(vk)`.
/// Bit 0 (`0x0001`) is global/non-idempotent and MUST NEVER be treated as current pressed state.
#[inline]
pub fn is_vk_currently_down(raw_async_state: i16) -> bool {
    ((raw_async_state as u16) & 0x8000) != 0
}

fn read_os_vk_state(vk: u16) -> i16 {
    unsafe { GetAsyncKeyState(i32::from(vk)) }
}

fn ledger_apply_input(ledger: &mut InputLedger, item: &INPUT) {
    unsafe {
        if item.r#type == INPUT_KEYBOARD {
            let vk = item.Anonymous.ki.wVk.0;
            let flags = item.Anonymous.ki.dwFlags;
            if vk != 0 && (flags & KEYEVENTF_UNICODE).0 == 0 {
                if (flags & KEYEVENTF_KEYUP).0 != 0 {
                    ledger.record_key_up(vk);
                } else {
                    ledger.record_key_down(vk);
                }
            }
        } else if item.r#type == INPUT_MOUSE {
            let flags = item.Anonymous.mi.dwFlags;
            if (flags & MOUSEEVENTF_LEFTDOWN).0 != 0 {
                ledger.record_mouse_down(MouseBtn::Left);
            }
            if (flags & MOUSEEVENTF_LEFTUP).0 != 0 {
                ledger.record_mouse_up(MouseBtn::Left);
            }
            if (flags & MOUSEEVENTF_RIGHTDOWN).0 != 0 {
                ledger.record_mouse_down(MouseBtn::Right);
            }
            if (flags & MOUSEEVENTF_RIGHTUP).0 != 0 {
                ledger.record_mouse_up(MouseBtn::Right);
            }
            if (flags & MOUSEEVENTF_MIDDLEDOWN).0 != 0 {
                ledger.record_mouse_down(MouseBtn::Middle);
            }
            if (flags & MOUSEEVENTF_MIDDLEUP).0 != 0 {
                ledger.record_mouse_up(MouseBtn::Middle);
            }
        }
    }
}

/// Core SendInput helper with partial-send detection and InputLedger tracking.
/// On partial send (`sent < items.len()`), NEVER clears the ledger — preserves unclosed entries
/// and transitions `InputState` to `Unknown` immediately.
fn send_inputs_with<F>(
    ledger: &mut InputLedger,
    items: &[INPUT],
    sender: F,
) -> Result<(), String>
where
    F: FnOnce(&[INPUT]) -> u32,
{
    if items.is_empty() {
        return Ok(());
    }
    let expected = items.len();
    let sent = sender(items) as usize;
    let applied = sent.min(expected);
    for item in &items[..applied] {
        ledger_apply_input(ledger, item);
    }
    if sent != expected {
        ledger.last_inject_error = true;
        set_input_state(InputState::Unknown);
        return Err(format!(
            "Win32 SendInput partial/failed: sent {sent}/{expected} events (UIPI or secure desktop); InputState=Unknown"
        ));
    }
    Ok(())
}

/// Full ledger-backed release + OS high-bit (`0x8000`) readback verification.
/// Transitions to `Clean` ONLY when all 4 conditions hold; otherwise remains `Unknown`.
pub fn release_all_inputs_and_verify_with<S, R>(
    ledger: &mut InputLedger,
    sender: S,
    reader: R,
) -> Result<InputState, String>
where
    S: FnOnce(&[INPUT]) -> u32,
    R: Fn(u16) -> i16,
{
    set_input_state(InputState::Releasing);

    let mut keys_to_release: HashSet<u16> = BASE_MODIFIER_VKS.into_iter().collect();
    for &vk in &ledger.pressed_keys {
        keys_to_release.insert(vk);
    }
    let mut mouse_to_release: Vec<MouseBtn> = ledger.pressed_mouse.iter().copied().collect();
    for btn in [MouseBtn::Left, MouseBtn::Right, MouseBtn::Middle] {
        if !mouse_to_release.contains(&btn) {
            mouse_to_release.push(btn);
        }
    }

    let mut release_events: Vec<INPUT> = Vec::with_capacity(keys_to_release.len() + mouse_to_release.len());
    let mut ordered_keys: Vec<u16> = keys_to_release.into_iter().collect();
    ordered_keys.sort_unstable();
    for &vk in &ordered_keys {
        release_events.push(INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk),
                    wScan: 0,
                    dwFlags: KEYEVENTF_KEYUP,
                    time: 0,
                    dwExtraInfo: SYNTHETIC_TAG,
                },
            },
        });
    }
    for &btn in &mouse_to_release {
        release_events.push(make_mouse_input(btn.up_flag(), 0, 0, 0));
    }

    let expected = release_events.len();
    let sent = sender(&release_events) as usize;
    let applied = sent.min(expected);
    for item in &release_events[..applied] {
        ledger_apply_input(ledger, item);
    }
    AI_INJECTING.store(false, Ordering::Release);

    if sent != expected {
        ledger.last_inject_error = true;
        set_input_state(InputState::Unknown);
        return Err(format!(
            "UnknownInputState: release SendInput partial {sent}/{expected}; ledger retained"
        ));
    }

    // Condition 3: readback ONLY high bit (0x8000) for all released keys, modifiers, and mouse buttons
    for &vk in &ordered_keys {
        if is_vk_currently_down(reader(vk)) {
            ledger.last_inject_error = true;
            set_input_state(InputState::Unknown);
            return Err(format!(
                "UnknownInputState: key VK 0x{vk:02X} still pressed (bit 15 set)"
            ));
        }
    }
    for &btn in &mouse_to_release {
        if is_vk_currently_down(reader(btn.vk())) {
            ledger.last_inject_error = true;
            set_input_state(InputState::Unknown);
            return Err(format!(
                "UnknownInputState: mouse button {btn:?} still pressed (bit 15 set)"
            ));
        }
    }

    if !ledger.is_empty() {
        ledger.last_inject_error = true;
        set_input_state(InputState::Unknown);
        return Err("UnknownInputState: ledger not empty after release".into());
    }

    ledger.last_inject_error = false;
    set_input_state(InputState::Clean);
    Ok(InputState::Clean)
}

/// Production entry: release all ledger-tracked keys/mouse buttons + base modifiers and verify via `GetAsyncKeyState(0x8000)`.
pub fn release_all_inputs_and_verify() -> Result<InputState, String> {
    let mut guard = global_ledger().lock().unwrap_or_else(|e| e.into_inner());
    release_all_inputs_and_verify_with(
        &mut guard,
        |events| unsafe { SendInput(events, core::mem::size_of::<INPUT>() as i32) },
        read_os_vk_state,
    )
}

/// Safe startup/reconnect initialization: never assumes `Clean`; probes OS high-bit state first.
pub fn safe_initialize_input_state() -> Result<InputState, String> {
    release_all_inputs_and_verify()
}

/// Explicit recovery reset from `Unknown` -> `Releasing` -> `Clean` (fails back to `Unknown` if any key still pressed).
#[allow(dead_code)]
pub fn safe_reset_input() -> Result<InputState, String> {
    release_all_inputs_and_verify()
}

fn now_ms() -> u64 {
    (INPUT_EPOCH
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis() as u64)
        .saturating_add(1)
}

pub fn is_ai_injecting() -> bool {
    AI_INJECTING.load(Ordering::Acquire)
}

pub fn note_user_pointer_motion() {
    LAST_USER_MOVE_MS.store(now_ms(), Ordering::Release);
}

pub fn user_pointer_recently_moved(within_ms: u64) -> bool {
    let last = LAST_USER_MOVE_MS.load(Ordering::Acquire);
    last > 0 && now_ms().saturating_sub(last) < within_ms
}

fn wait_for_user_pointer_pause() {
    // Politely wait up to 160ms if the user is actively moving the physical mouse
    for _ in 0..8 {
        if !user_pointer_recently_moved(140) {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
}

pub fn get_cursor_pos() -> Option<(i32, i32)> {
    unsafe {
        let mut pt = POINT::default();
        if GetCursorPos(&mut pt).is_ok() {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }
}

struct InjectGuard;

impl InjectGuard {
    fn enter() -> Self {
        AI_INJECTING.store(true, Ordering::Release);
        Self
    }
}

impl Drop for InjectGuard {
    fn drop(&mut self) {
        AI_INJECTING.store(false, Ordering::Release);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FrameMapping {
    pub frame_w: u32,
    pub frame_h: u32,
    pub bounds_x: i32,
    pub bounds_y: i32,
    pub bounds_w: i32,
    pub bounds_h: i32,
}

impl FrameMapping {
    pub fn map_to_screen(&self, fx: f64, fy: f64) -> (i32, i32) {
        let fw = (self.frame_w.max(1)) as f64;
        let fh = (self.frame_h.max(1)) as f64;
        let bw = (self.bounds_w.max(1)) as f64;
        let bh = (self.bounds_h.max(1)) as f64;
        let rx = if fw <= 1.0 { 0.0 } else { (fx.clamp(0.0, fw - 1.0)) / (fw - 1.0) };
        let ry = if fh <= 1.0 { 0.0 } else { (fy.clamp(0.0, fh - 1.0)) / (fh - 1.0) };
        let sx = self.bounds_x + (rx * (bw - 1.0).max(0.0)).round() as i32;
        let sy = self.bounds_y + (ry * (bh - 1.0).max(0.0)).round() as i32;
        (sx, sy)
    }
}

fn process_integrity_rid(proc_handle: HANDLE) -> Option<u32> {
    unsafe {
        let mut token = HANDLE::default();
        if OpenProcessToken(proc_handle, TOKEN_QUERY, &mut token).is_err() {
            return None;
        }
        let mut needed: u32 = 0;
        let _ = GetTokenInformation(token, TokenIntegrityLevel, None, 0, &mut needed);
        if needed == 0 || needed > 4096 {
            let _ = CloseHandle(token);
            return None;
        }
        let mut buf = vec![0u8; needed as usize];
        let ok = GetTokenInformation(
            token,
            TokenIntegrityLevel,
            Some(buf.as_mut_ptr() as *mut core::ffi::c_void),
            needed,
            &mut needed,
        );
        let _ = CloseHandle(token);
        if ok.is_err() {
            return None;
        }
        let tml = &*(buf.as_ptr() as *const TOKEN_MANDATORY_LABEL);
        let sid = tml.Label.Sid;
        if sid.is_invalid() {
            return None;
        }
        let count_ptr = GetSidSubAuthorityCount(sid);
        if count_ptr.is_null() || *count_ptr == 0 {
            return None;
        }
        let last_idx = (*count_ptr as u32) - 1;
        let sub_ptr = GetSidSubAuthority(sid, last_idx);
        if sub_ptr.is_null() {
            return None;
        }
        Some(*sub_ptr)
    }
}

fn guard_uipi_target(target_pt: Option<(i32, i32)>) -> Result<(), String> {
    unsafe {
        if IsUserAnAdmin().as_bool() {
            return Ok(());
        }
        let self_rid = process_integrity_rid(GetCurrentProcess()).unwrap_or(0x2000);
        if self_rid >= 0x3000 {
            return Ok(());
        }
        let hwnd: HWND = match target_pt {
            Some((x, y)) => WindowFromPoint(POINT { x, y }),
            None => GetForegroundWindow(),
        };
        if hwnd.0.is_null() {
            return Ok(());
        }
        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        if pid == 0 || pid == std::process::id() {
            return Ok(());
        }
        let Ok(proc_h) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return Err("Windows UIPI: target window is running elevated as Administrator".into());
        };
        let target_rid = process_integrity_rid(proc_h);
        let _ = CloseHandle(proc_h);
        if let Some(trid) = target_rid {
            if trid > self_rid {
                return Err(format!(
                    "Windows UIPI blocked input: target window integrity (0x{trid:X}) exceeds client (0x{self_rid:X})"
                ));
            }
        }
        Ok(())
    }
}

fn normalize_virtual_abs(px: i32, py: i32) -> (i32, i32) {
    let (vx, vy, vw, vh) = virtual_screen_physical_bounds();
    let span_w = (vw - 1).max(1) as f64;
    let span_h = (vh - 1).max(1) as f64;
    let rel_x = ((px - vx) as f64).clamp(0.0, span_w);
    let rel_y = ((py - vy) as f64).clamp(0.0, span_h);
    let ax = ((rel_x * 65535.0) / span_w).round() as i32;
    let ay = ((rel_y * 65535.0) / span_h).round() as i32;
    (ax.clamp(0, 65535), ay.clamp(0, 65535))
}

fn send_inputs(items: &[INPUT]) -> Result<(), String> {
    let mut guard = global_ledger().lock().unwrap_or_else(|e| e.into_inner());
    send_inputs_with(&mut guard, items, |ev| unsafe {
        SendInput(ev, core::mem::size_of::<INPUT>() as i32)
    })
}

fn make_mouse_input(flags: windows::Win32::UI::Input::KeyboardAndMouse::MOUSE_EVENT_FLAGS, dx: i32, dy: i32, data: i32) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: data as u32,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: SYNTHETIC_TAG,
            },
        },
    }
}

fn is_extended_vk(vk: u16) -> bool {
    matches!(
        vk,
        0x21..=0x28 | 0x2D | 0x2E | 0x5B | 0x5C | 0x6F | 0xA3 | 0xA5
    )
}

fn make_vk_input(vk: u16, key_up: bool) -> INPUT {
    let mut flags = if key_up {
        KEYEVENTF_KEYUP
    } else {
        windows::Win32::UI::Input::KeyboardAndMouse::KEYBD_EVENT_FLAGS(0)
    };
    if is_extended_vk(vk) {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    let scan = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) as u16 };
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(vk),
                wScan: scan,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: SYNTHETIC_TAG,
            },
        },
    }
}

fn make_unicode_inputs(text: &str) -> Vec<INPUT> {
    let mut out = Vec::with_capacity(text.len() * 2);
    for ch in text.chars() {
        if ch == '\r' {
            continue;
        }
        if ch == '\n' {
            out.push(make_vk_input(0x0D, false));
            out.push(make_vk_input(0x0D, true));
            continue;
        }
        if ch == '\t' {
            out.push(make_vk_input(0x09, false));
            out.push(make_vk_input(0x09, true));
            continue;
        }
        let mut utf16 = [0u16; 2];
        for &unit in ch.encode_utf16(&mut utf16).iter() {
            out.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(0),
                        wScan: unit,
                        dwFlags: KEYEVENTF_UNICODE,
                        time: 0,
                        dwExtraInfo: SYNTHETIC_TAG,
                    },
                },
            });
            out.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(0),
                        wScan: unit,
                        dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: SYNTHETIC_TAG,
                    },
                },
            });
        }
    }
    out
}

fn move_abs(px: i32, py: i32) -> Result<(), String> {
    let (ax, ay) = normalize_virtual_abs(px, py);
    send_inputs(&[make_mouse_input(
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        ax,
        ay,
        0,
    )])
}

/// Smoothly draw a continuous polyline stroke using Win32 SendInput (for SVG Bezier brush engine).
pub fn execute_stroke_polyline(points: &[(i32, i32)]) -> Result<(), String> {
    if points.len() < 2 {
        return Ok(());
    }
    if current_input_state() == InputState::Unknown {
        return Err(
            "UnknownInputState: stroke polyline blocked; run safe_initialize_input_state/safe_reset_input first".into(),
        );
    }
    let _guard = InjectGuard::enter();
    set_input_state(InputState::Injecting);
    let run_res = (|| -> Result<(), String> {
        let first = points[0];
        guard_uipi_target(Some(first))?;
        move_abs(first.0, first.1)?;
        thread::sleep(Duration::from_millis(12));
        send_inputs(&[make_mouse_input(MOUSEEVENTF_LEFTDOWN, 0, 0, 0)])?;
        thread::sleep(Duration::from_millis(8));
        for &(px, py) in &points[1..] {
            let _ = move_abs(px, py);
            thread::sleep(Duration::from_millis(4));
        }
        thread::sleep(Duration::from_millis(8));
        send_inputs(&[make_mouse_input(MOUSEEVENTF_LEFTUP, 0, 0, 0)])?;
        thread::sleep(Duration::from_millis(14));
        Ok(())
    })();
    let _ = release_all_inputs_and_verify();
    run_res
}

fn scroll_pixels_to_ticks(delta: i32) -> i32 {
    let n = delta.abs();
    if n == 0 {
        0
    } else if n <= 20 {
        n.clamp(1, 20)
    } else {
        (n / 60).clamp(1, 20)
    }
}

fn resolve_vk(name: &str, in_combo: bool) -> Option<u16> {
    let k = name.trim().to_ascii_lowercase();
    if k.len() == 1 {
        let b = k.as_bytes()[0];
        if b.is_ascii_lowercase() {
            return Some((b - b'a' + b'A') as u16);
        }
        if b.is_ascii_digit() {
            return Some(b as u16);
        }
    }
    match k.as_str() {
        "cmd" | "command" => Some(if in_combo { 0x11 } else { 0x5B }),
        "win" | "super" | "meta" | "windows" => Some(0x5B),
        "ctrl" | "control" => Some(0x11),
        "alt" | "option" => Some(0x12),
        "shift" => Some(0x10),
        "enter" | "return" => Some(0x0D),
        "tab" => Some(0x09),
        "space" | "spacebar" => Some(0x20),
        "esc" | "escape" => Some(0x1B),
        "backspace" => Some(0x08),
        "delete" | "del" => Some(0x2E),
        "insert" | "ins" => Some(0x2D),
        "home" => Some(0x24),
        "end" => Some(0x23),
        "pageup" | "pgup" => Some(0x21),
        "pagedown" | "pgdn" => Some(0x22),
        "left" => Some(0x25),
        "up" => Some(0x26),
        "right" => Some(0x27),
        "down" => Some(0x28),
        "f1" => Some(0x70),
        "f2" => Some(0x71),
        "f3" => Some(0x72),
        "f4" => Some(0x73),
        "f5" => Some(0x74),
        "f6" => Some(0x75),
        "f7" => Some(0x76),
        "f8" => Some(0x77),
        "f9" => Some(0x78),
        "f10" => Some(0x79),
        "f11" => Some(0x7A),
        "f12" => Some(0x7B),
        "-" | "minus" => Some(0xBD),
        "=" | "equal" | "plus" => Some(0xBB),
        "[" => Some(0xDB),
        "]" => Some(0xDD),
        "\\" => Some(0xDC),
        ";" => Some(0xBA),
        "'" => Some(0xDE),
        "," => Some(0xBC),
        "." => Some(0xBE),
        "/" => Some(0xBF),
        "`" => Some(0xC0),
        _ => None,
    }
}

fn unquote_wire_arg(raw: &str) -> String {
    let t = raw.trim();
    if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        if let Ok(s) = serde_json::from_str::<String>(t) {
            return s;
        }
    }
    t.trim_matches('"').trim_matches('\'').to_string()
}

pub fn execute_wire_command(line: &str, mapping: Option<FrameMapping>, dry_run: bool) -> Result<(), String> {
    let s = line.trim();
    if s.is_empty() || dry_run {
        return Ok(());
    }
    if current_input_state() == InputState::Unknown {
        return Err(
            "UnknownInputState: input state is not verified Clean; run safe_initialize_input_state/safe_reset_input first".into(),
        );
    }
    set_input_state(InputState::Injecting);
    let (verb_raw, rest_raw) = match s.split_once(char::is_whitespace) {
        Some((v, r)) => (v.to_ascii_lowercase(), r.trim()),
        None => (s.to_ascii_lowercase(), ""),
    };

    if verb_raw == "done" || verb_raw == "noop" {
        return Ok(());
    }
    if verb_raw == "wait" {
        let ms: u64 = rest_raw.parse::<f64>().unwrap_or(200.0).round().clamp(0.0, 2000.0) as u64;
        thread::sleep(Duration::from_millis(ms));
        return Ok(());
    }
    if verb_raw == "type" {
        guard_uipi_target(None)?;
        let _guard = InjectGuard::enter();
        let txt = unquote_wire_arg(rest_raw);
        if txt.is_empty() {
            return Ok(());
        }
        if should_use_clipboard_paste(&txt) && paste_text_via_win32_clipboard(&txt).is_ok() {
            return Ok(());
        }
        let events = make_unicode_inputs(&txt);
        for chunk in events.chunks(64) {
            send_inputs(chunk)?;
            if chunk.len() == 64 {
                thread::sleep(Duration::from_millis(8));
            }
        }
        if !events.is_empty() {
            thread::sleep(Duration::from_millis(15));
        }
        return Ok(());
    }
    if verb_raw == "press" || verb_raw == "hotkey" {
        guard_uipi_target(None)?;
        let _guard = InjectGuard::enter();
        let keys: Vec<&str> = rest_raw.split('+').map(str::trim).filter(|k| !k.is_empty()).collect();
        if keys.is_empty() {
            return Ok(());
        }
        let in_combo = keys.len() >= 2;
        let vks: Vec<u16> = keys.iter().filter_map(|k| resolve_vk(k, in_combo)).collect();
        if vks.is_empty() && keys.len() == 1 {
            return send_inputs(&make_unicode_inputs(keys[0]));
        }
        let (mods, non_mods) = split_combo_vks(&vks);
        if in_combo && !mods.is_empty() && !non_mods.is_empty() {
            let down_mods: Vec<INPUT> = mods.iter().map(|&vk| make_vk_input(vk, false)).collect();
            send_inputs(&down_mods)?;
            thread::sleep(Duration::from_millis(25));
            let mut key_res = Ok(());
            for &vk in &non_mods {
                if let Err(err) = send_inputs(&[make_vk_input(vk, false)]) {
                    key_res = Err(err);
                    break;
                }
                thread::sleep(Duration::from_millis(30));
                let _ = send_inputs(&[make_vk_input(vk, true)]);
                thread::sleep(Duration::from_millis(15));
            }
            let up_mods: Vec<INPUT> = mods.iter().rev().map(|&vk| make_vk_input(vk, true)).collect();
            let _ = send_inputs(&up_mods);
            return key_res;
        }
        let mut pressed = Vec::with_capacity(vks.len());
        for &vk in &vks {
            send_inputs(&[make_vk_input(vk, false)])?;
            pressed.push(vk);
            thread::sleep(Duration::from_millis(if in_combo { 15 } else { 6 }));
        }
        for &vk in pressed.iter().rev() {
            let _ = send_inputs(&[make_vk_input(vk, true)]);
        }
        return Ok(());
    }

    // Pointer commands require an active frame-to-screen mapping
    let Some(map) = mapping else {
        return Err("no_frame_mapping".into());
    };
    let parts: Vec<&str> = rest_raw.split_whitespace().collect();

    match verb_raw.as_str() {
        "move" if parts.len() >= 2 => {
            let fx: f64 = parts[0].parse().map_err(|_| "invalid x")?;
            let fy: f64 = parts[1].parse().map_err(|_| "invalid y")?;
            let (px, py) = map.map_to_screen(fx, fy);
            let _guard = InjectGuard::enter();
            move_abs(px, py)
        }
        "click" | "double" | "double_click" | "right_click" if parts.len() >= 2 => {
            let fx: f64 = parts[0].parse().map_err(|_| "invalid x")?;
            let fy: f64 = parts[1].parse().map_err(|_| "invalid y")?;
            let (px, py) = map.map_to_screen(fx, fy);
            guard_uipi_target(Some((px, py)))?;
            wait_for_user_pointer_pause();

            let _guard = InjectGuard::enter();
            let home_cursor = get_cursor_pos();
            move_abs(px, py)?;
            thread::sleep(Duration::from_millis(10));

            let btn = if verb_raw == "right_click" {
                "right"
            } else if parts.len() >= 3 {
                parts[2]
            } else {
                "left"
            };
            let (down_f, up_f) = match btn {
                "right" => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
                "middle" => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
                _ => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            };
            send_inputs(&[make_mouse_input(down_f, 0, 0, 0)])?;
            thread::sleep(Duration::from_millis(CLICK_HOLD_MS));
            send_inputs(&[make_mouse_input(up_f, 0, 0, 0)])?;
            if verb_raw == "double" || verb_raw == "double_click" {
                thread::sleep(Duration::from_millis(35));
                send_inputs(&[make_mouse_input(down_f, 0, 0, 0)])?;
                thread::sleep(Duration::from_millis(CLICK_HOLD_MS));
                send_inputs(&[make_mouse_input(up_f, 0, 0, 0)])?;
            }
            // Keep pointer over target briefly so context menus/Electron apps read the click location cleanly,
            // then restore the user's original cursor position (Pointer Lease).
            let stay_ms = if btn == "right" {
                RIGHT_CLICK_STAY_MS
            } else {
                CLICK_STAY_MS
            };
            thread::sleep(Duration::from_millis(stay_ms));
            if let Some((hx, hy)) = home_cursor {
                let _ = move_abs(hx, hy);
            }
            Ok(())
        }
        "drag" if parts.len() >= 4 => {
            let x1: f64 = parts[0].parse().map_err(|_| "invalid x1")?;
            let y1: f64 = parts[1].parse().map_err(|_| "invalid y1")?;
            let x2: f64 = parts[2].parse().map_err(|_| "invalid x2")?;
            let y2: f64 = parts[3].parse().map_err(|_| "invalid y2")?;
            let (px1, py1) = map.map_to_screen(x1, y1);
            let (px2, py2) = map.map_to_screen(x2, y2);
            guard_uipi_target(Some((px1, py1)))?;
            wait_for_user_pointer_pause();
            let _guard = InjectGuard::enter();
            let home_cursor = get_cursor_pos();
            move_abs(px1, py1)?;
            thread::sleep(Duration::from_millis(15));
            send_inputs(&[make_mouse_input(MOUSEEVENTF_LEFTDOWN, 0, 0, 0)])?;
            let steps = 14;
            for i in 1..=steps {
                let t = (i as f64) / (steps as f64);
                let ix = (px1 as f64 + ((px2 - px1) as f64) * t).round() as i32;
                let iy = (py1 as f64 + ((py2 - py1) as f64) * t).round() as i32;
                let _ = move_abs(ix, iy);
                thread::sleep(Duration::from_millis(10));
            }
            let res = send_inputs(&[make_mouse_input(MOUSEEVENTF_LEFTUP, 0, 0, 0)]);
            thread::sleep(Duration::from_millis(CLICK_STAY_MS));
            if let Some((hx, hy)) = home_cursor {
                let _ = move_abs(hx, hy);
            }
            res
        }
        "scroll" if parts.len() >= 4 => {
            let fx: f64 = parts[0].parse().map_err(|_| "invalid x")?;
            let fy: f64 = parts[1].parse().map_err(|_| "invalid y")?;
            let dx: i32 = parts[2].parse::<f64>().unwrap_or(0.0).round() as i32;
            let dy: i32 = parts[3].parse::<f64>().unwrap_or(0.0).round() as i32;
            let (px, py) = map.map_to_screen(fx, fy);
            guard_uipi_target(Some((px, py)))?;
            wait_for_user_pointer_pause();
            let _guard = InjectGuard::enter();
            let home_cursor = get_cursor_pos();
            move_abs(px, py)?;
            let mut evs = Vec::new();
            if dy != 0 {
                let ticks = scroll_pixels_to_ticks(dy);
                let signed = if dy > 0 { -ticks } else { ticks };
                evs.push(make_mouse_input(MOUSEEVENTF_WHEEL, 0, 0, signed * (WHEEL_DELTA as i32)));
            }
            if dx != 0 {
                let ticks = scroll_pixels_to_ticks(dx);
                let signed = if dx > 0 { ticks } else { -ticks };
                evs.push(make_mouse_input(MOUSEEVENTF_HWHEEL, 0, 0, signed * (WHEEL_DELTA as i32)));
            }
            let res = send_inputs(&evs);
            thread::sleep(Duration::from_millis(12));
            if let Some((hx, hy)) = home_cursor {
                let _ = move_abs(hx, hy);
            }
            res
        }
        _ => Err("no_frame_mapping".into()),
    }
}

fn is_modifier_vk(vk: u16) -> bool {
    matches!(
        vk,
        0x10 | 0x11 | 0x12 | 0x5B | 0x5C | 0xA0 | 0xA1 | 0xA2 | 0xA3 | 0xA4 | 0xA5
    )
}

/// Reliably release all tracked keys/mouse buttons + base modifiers and verify via `GetAsyncKeyState(0x8000)`.
pub fn release_all_modifiers() {
    let _ = release_all_inputs_and_verify();
}

fn split_combo_vks(vks: &[u16]) -> (Vec<u16>, Vec<u16>) {
    let mods = vks.iter().copied().filter(|&vk| is_modifier_vk(vk)).collect();
    let non_mods = vks.iter().copied().filter(|&vk| !is_modifier_vk(vk)).collect();
    (mods, non_mods)
}

/// Use Win32 native clipboard paste (`CF_UNICODETEXT` + `Ctrl+V`) for CJK/non-ASCII, multiline,
/// or longer strings (>12 chars), while keeping short pure-ASCII inputs (e.g. Calculator `240-65`) on direct SendInput.
pub fn should_use_clipboard_paste(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    text.chars().count() > 12
        || text.contains('\n')
        || text.contains('\r')
        || text.bytes().any(|b| b >= 0x80)
}

fn open_clipboard_with_retry() -> Result<(), String> {
    for _ in 0..5 {
        if unsafe { OpenClipboard(None) }.is_ok() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(10));
    }
    Err("OpenClipboard busy".into())
}

fn read_clipboard_unicode_text() -> Option<Vec<u16>> {
    open_clipboard_with_retry().ok()?;
    unsafe {
        let res = GetClipboardData(CF_UNICODETEXT).ok().and_then(|h| {
            let ptr = GlobalLock(HGLOBAL(h.0)) as *const u16;
            if ptr.is_null() {
                return None;
            }
            let mut len = 0usize;
            while len < 1_048_576 && *ptr.add(len) != 0 {
                len += 1;
            }
            let data = std::slice::from_raw_parts(ptr, len + 1).to_vec();
            let _ = GlobalUnlock(HGLOBAL(h.0));
            Some(data)
        });
        let _ = CloseClipboard();
        res
    }
}

fn write_clipboard_unicode_wide(wide_nul: &[u16]) -> Result<(), String> {
    open_clipboard_with_retry()?;
    unsafe {
        if EmptyClipboard().is_err() {
            let _ = CloseClipboard();
            return Err("EmptyClipboard failed".into());
        }
        let byte_len = wide_nul.len().saturating_mul(2);
        let Ok(hmem) = GlobalAlloc(GMEM_MOVEABLE, byte_len) else {
            let _ = CloseClipboard();
            return Err("GlobalAlloc failed".into());
        };
        let ptr = GlobalLock(hmem) as *mut u16;
        if ptr.is_null() {
            let _ = GlobalFree(Some(hmem));
            let _ = CloseClipboard();
            return Err("GlobalLock failed".into());
        }
        std::ptr::copy_nonoverlapping(wide_nul.as_ptr(), ptr, wide_nul.len());
        let _ = GlobalUnlock(hmem);
        if SetClipboardData(CF_UNICODETEXT, Some(HANDLE(hmem.0))).is_err() {
            let _ = GlobalFree(Some(hmem));
            let _ = CloseClipboard();
            return Err("SetClipboardData failed".into());
        }
        let _ = CloseClipboard();
    }
    Ok(())
}

fn send_ctrl_v_atomic() -> Result<(), String> {
    send_inputs(&[make_vk_input(0x11, false)])?;
    thread::sleep(Duration::from_millis(25));
    let res = send_inputs(&[make_vk_input(b'V' as u16, false)]);
    if res.is_ok() {
        thread::sleep(Duration::from_millis(30));
        let _ = send_inputs(&[make_vk_input(b'V' as u16, true)]);
        thread::sleep(Duration::from_millis(15));
    }
    let _ = send_inputs(&[make_vk_input(0x11, true)]);
    res
}

fn paste_text_via_win32_clipboard(text: &str) -> Result<(), String> {
    let saved = read_clipboard_unicode_text();
    let normalized = text.replace("\r\n", "\n").replace('\n', "\r\n");
    let wide: Vec<u16> = normalized.encode_utf16().chain(std::iter::once(0)).collect();
    write_clipboard_unicode_wide(&wide)?;
    thread::sleep(Duration::from_millis(12));
    let paste_res = send_ctrl_v_atomic();
    // Wait briefly so target app (Chrome/WeChat/Notepad) finishes reading clipboard before restoring user's text
    thread::sleep(Duration::from_millis(45));
    if let Some(prev) = saved {
        let _ = write_clipboard_unicode_wide(&prev);
    }
    paste_res
}

#[cfg(test)]
mod tests {
    use super::{
        is_ai_injecting, note_user_pointer_motion, split_combo_vks, user_pointer_recently_moved,
        InjectGuard,
    };

    #[test]
    fn inject_guard_toggles_atomic_flag_cleanly() {
        assert!(!is_ai_injecting());
        {
            let _g = InjectGuard::enter();
            assert!(is_ai_injecting());
        }
        assert!(!is_ai_injecting());
        note_user_pointer_motion();
        assert!(user_pointer_recently_moved(500));
    }

    #[test]
    fn split_combo_vks_separates_modifiers_for_atomic_hotkeys() {
        let (mods, keys) = split_combo_vks(&[0x11, 0x10, 0x53]); // Ctrl+Shift+S
        assert_eq!(mods, vec![0x11, 0x10]);
        assert_eq!(keys, vec![0x53]);
    }

    #[test]
    fn clipboard_paste_routing_keeps_short_ascii_direct_and_pastes_cjk_or_long() {
        assert!(!super::should_use_clipboard_paste("240-65"));
        assert!(!super::should_use_clipboard_paste("128*45+360"));
        assert!(super::should_use_clipboard_paste("王泽阳"));
        assert!(super::should_use_clipboard_paste("test@example.com"));
        assert!(super::should_use_clipboard_paste("line1\nline2"));
    }

    #[test]
    fn async_key_state_uses_only_high_bit_0x8000_and_ignores_low_bit() {
        assert!(super::is_vk_currently_down(-32768)); // 0x8000
        assert!(super::is_vk_currently_down(-32767)); // 0x8001
        assert!(!super::is_vk_currently_down(0x0001)); // low bit only MUST NOT count as pressed
        assert!(!super::is_vk_currently_down(0x0000));
    }

    #[test]
    fn partial_send_input_preserves_ledger_and_transitions_to_unknown() {
        let mut ledger = super::InputLedger::default();
        let evs = vec![
            super::make_vk_input(0x41, false), // 'A' down
            super::make_mouse_input(super::MOUSEEVENTF_LEFTDOWN, 0, 0, 0),
            super::make_vk_input(0x41, true),  // 'A' up (simulated dropped!)
        ];
        // Partial send: only first 2 events sent -> ledger MUST retain 'A' and Left mouse down
        let res = super::send_inputs_with(&mut ledger, &evs, |_| 2);
        assert!(res.is_err());
        assert_eq!(super::current_input_state(), super::InputState::Unknown);
        assert!(ledger.pressed_keys.contains(&0x41));
        assert!(ledger.pressed_mouse.contains(&super::MouseBtn::Left));
        assert!(ledger.last_inject_error);

        // Unknown state blocks new non-dry commands
        let blocked = super::execute_wire_command("press enter", None, false);
        assert!(blocked.is_err());
        assert!(blocked.unwrap_err().contains("UnknownInputState"));

        // If user is still physically holding 'A' (0x8000), release MUST stay Unknown
        let still_held = super::release_all_inputs_and_verify_with(
            &mut ledger,
            |items| items.len() as u32,
            |vk| if vk == 0x41 { -32768 } else { 0x0001 }, // low bit 0x0001 on others ignored
        );
        assert!(still_held.is_err());
        assert_eq!(super::current_input_state(), super::InputState::Unknown);

        // Once all keys/buttons read back bit15==0 (even with low bit 0x0001 set), transitions to Clean
        let recovered = super::release_all_inputs_and_verify_with(
            &mut ledger,
            |items| items.len() as u32,
            |_| 0x0001,
        );
        assert_eq!(recovered.ok(), Some(super::InputState::Clean));
        assert_eq!(super::current_input_state(), super::InputState::Clean);
        assert!(ledger.is_empty());
    }

    #[test]
    fn release_partial_send_stays_unknown_and_retains_unreleased_ledger() {
        let mut ledger = super::InputLedger::default();
        ledger.record_key_down(0x42);
        ledger.record_mouse_down(super::MouseBtn::Right);
        // Simulate SendInput failing completely (0 events sent)
        let res = super::release_all_inputs_and_verify_with(&mut ledger, |_| 0, |_| 0);
        assert!(res.is_err());
        assert_eq!(super::current_input_state(), super::InputState::Unknown);
        assert!(ledger.pressed_keys.contains(&0x42));
        assert!(ledger.pressed_mouse.contains(&super::MouseBtn::Right));
    }

    #[test]
    fn stroke_polyline_rejects_unknown_input_state() {
        let _lock = super::global_sync_input_mutex().lock().unwrap_or_else(|e| e.into_inner());
        super::set_input_state(super::InputState::Unknown);
        let res = super::execute_stroke_polyline(&[(10, 10), (20, 20)]);
        assert!(res.is_err());
        assert!(res.unwrap_err().contains("UnknownInputState"));
    }
}
