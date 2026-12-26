use std::env;
use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use tauri::{AppHandle, Emitter};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMNCRP_DISABLED, DWMWCP_DONOTROUND, DWMWA_NCRENDERING_POLICY,
    DWMWA_WINDOW_CORNER_PREFERENCE,
};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, RegisterHotKey, UnregisterHotKey, MOD_ALT, MOD_NOREPEAT,
};
use windows::Win32::UI::Shell::{IsUserAnAdmin, ShellExecuteW};
use windows::Win32::UI::WindowsAndMessaging::{
    GetCursorPos, GetMessageW, GetSystemMetrics, GetWindowLongPtrW, GetWindowRect,
    SetForegroundWindow, SetWindowDisplayAffinity, SetWindowLongPtrW, SetWindowPos, ShowWindow,
    GWL_EXSTYLE, HWND_TOPMOST, MSG, SM_CXSCREEN, SM_CXVIRTUALSCREEN, SM_CYSCREEN,
    SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SWP_FRAMECHANGED, SWP_NOACTIVATE,
    SWP_NOMOVE, SWP_NOSIZE, SW_SHOW, SW_SHOWNOACTIVATE, WDA_EXCLUDEFROMCAPTURE, WDA_NONE,
    WM_HOTKEY, WS_EX_APPWINDOW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT,
};

pub const ISLAND_STAGE_WIDTH: i32 = 600;
pub const ISLAND_STAGE_HEIGHT: i32 = 480;

pub struct IslandHitBox {
    pub width_logical: AtomicI32,
    pub height_logical: AtomicI32,
    pub top_logical: AtomicI32,
    pub pinned_open: AtomicBool,
    pub capture_stealth: AtomicBool,
}

impl IslandHitBox {
    pub fn new() -> Self {
        Self {
            width_logical: AtomicI32::new(192),
            height_logical: AtomicI32::new(38),
            top_logical: AtomicI32::new(8),
            pinned_open: AtomicBool::new(false),
            capture_stealth: AtomicBool::new(true),
        }
    }
}

#[inline]
fn to_hwnd(raw: isize) -> HWND {
    HWND(raw as *mut core::ffi::c_void)
}

pub fn is_elevated_admin() -> bool {
    unsafe { IsUserAnAdmin().as_bool() }
}

pub fn primary_screen_physical_size() -> (i32, i32) {
    unsafe {
        let w = GetSystemMetrics(SM_CXSCREEN).max(800);
        let h = GetSystemMetrics(SM_CYSCREEN).max(600);
        (w, h)
    }
}

pub fn virtual_screen_physical_bounds() -> (i32, i32, i32, i32) {
    unsafe {
        let x = GetSystemMetrics(SM_XVIRTUALSCREEN);
        let y = GetSystemMetrics(SM_YVIRTUALSCREEN);
        let w = GetSystemMetrics(SM_CXVIRTUALSCREEN);
        let h = GetSystemMetrics(SM_CYVIRTUALSCREEN);
        if w > 0 && h > 0 {
            (x, y, w, h)
        } else {
            let (pw, ph) = primary_screen_physical_size();
            (0, 0, pw, ph)
        }
    }
}

pub fn window_dpi_scale(raw_hwnd: isize) -> f64 {
    unsafe {
        let dpi = GetDpiForWindow(to_hwnd(raw_hwnd));
        if dpi >= 48 {
            (dpi as f64 / 96.0).clamp(1.0, 3.5)
        } else {
            1.0
        }
    }
}

pub fn configure_floating_window(raw_hwnd: isize, permanent_click_through: bool, stealth: bool) {
    let hwnd = to_hwnd(raw_hwnd);
    unsafe {
        // Disable outer DWM frame shadow so only the black Dynamic Island capsule itself is visible.
        let ncrp: i32 = DWMNCRP_DISABLED.0;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_NCRENDERING_POLICY,
            &ncrp as *const i32 as *const core::ffi::c_void,
            core::mem::size_of::<i32>() as u32,
        );
        let corner: i32 = DWMWCP_DONOTROUND.0;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            &corner as *const i32 as *const core::ffi::c_void,
            core::mem::size_of::<i32>() as u32,
        );

        let cur = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let mut next = (cur & !(WS_EX_APPWINDOW.0 as isize))
            | (WS_EX_TOOLWINDOW.0 as isize)
            | (WS_EX_TOPMOST.0 as isize)
            | (WS_EX_LAYERED.0 as isize);
        if permanent_click_through {
            next |= (WS_EX_TRANSPARENT.0 as isize) | (WS_EX_NOACTIVATE.0 as isize);
        } else {
            // Start click-through outside capsule; 60Hz hit-test loop toggles WS_EX_TRANSPARENT dynamically.
            next |= WS_EX_TRANSPARENT.0 as isize;
        }
        let _ = SetWindowLongPtrW(hwnd, GWL_EXSTYLE, next);
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOPMOST),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
        );
        let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
    }
    set_window_capture_stealth(raw_hwnd, stealth);
}

pub fn set_window_capture_stealth(raw_hwnd: isize, stealth: bool) {
    let hwnd = to_hwnd(raw_hwnd);
    unsafe {
        let affinity = if stealth {
            WDA_EXCLUDEFROMCAPTURE
        } else {
            WDA_NONE
        };
        let _ = SetWindowDisplayAffinity(hwnd, affinity);
    }
}

pub fn focus_island_window(raw_hwnd: isize) {
    let hwnd = to_hwnd(raw_hwnd);
    unsafe {
        let cur = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        if (cur & (WS_EX_TRANSPARENT.0 as isize)) != 0 {
            let _ = SetWindowLongPtrW(hwnd, GWL_EXSTYLE, cur & !(WS_EX_TRANSPARENT.0 as isize));
        }
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetForegroundWindow(hwnd);
    }
}

pub fn relaunch_self_as_admin() -> Result<(), String> {
    let exe = env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let exe_w: Vec<u16> = exe
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let args_w: Vec<u16> = OsStr::new("--adopt-backend")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let res = unsafe {
        ShellExecuteW(
            None,
            w!("runas"),
            PCWSTR(exe_w.as_ptr()),
            PCWSTR(args_w.as_ptr()),
            PCWSTR::null(),
            SW_SHOW,
        )
    };
    if (res.0 as isize) <= 32 {
        return Err(format!("UAC elevation cancelled or denied (code {})", res.0 as isize));
    }
    Ok(())
}

pub fn spawn_hit_test_and_hotkey_workers(
    app: AppHandle,
    island_hwnd: isize,
    hit_box: Arc<IslandHitBox>,
    on_double_esc: Arc<dyn Fn() + Send + Sync + 'static>,
) {
    let app_hit = app.clone();
    let hb = hit_box.clone();
    thread::Builder::new()
        .name("yu-island-hittest".into())
        .spawn(move || {
            let hwnd = to_hwnd(island_hwnd);
            let mut currently_transparent = true;
            let mut cursor_inside_prev = false;
            let mut mouse_down_prev = false;
            let mut last_esc_down = false;
            let mut last_esc_at: Option<Instant> = None;

            loop {
                thread::sleep(Duration::from_millis(16));
                unsafe {
                    // Double-Esc physical emergency stop detector
                    let esc_down = ((GetAsyncKeyState(0x1B) as u16) & 0x8000) != 0;
                    if esc_down && !last_esc_down {
                        let now = Instant::now();
                        if let Some(prev) = last_esc_at {
                            if now.duration_since(prev) <= Duration::from_millis(380) {
                                last_esc_at = None;
                                on_double_esc();
                            } else {
                                last_esc_at = Some(now);
                            }
                        } else {
                            last_esc_at = Some(now);
                        }
                    }
                    last_esc_down = esc_down;

                    let mut pt = POINT::default();
                    let mut rc = RECT::default();
                    if GetCursorPos(&mut pt).is_err() || GetWindowRect(hwnd, &mut rc).is_err() {
                        continue;
                    }
                    let scale = window_dpi_scale(island_hwnd);
                    let win_w = (rc.right - rc.left).max(1);
                    let cap_w = ((hb.width_logical.load(Ordering::Relaxed) as f64) * scale).round() as i32;
                    let cap_h = ((hb.height_logical.load(Ordering::Relaxed) as f64) * scale).round() as i32;
                    let cap_top_off = ((hb.top_logical.load(Ordering::Relaxed) as f64) * scale).round() as i32;
                    let pad = (8.0 * scale).round() as i32;

                    let cx = rc.left + win_w / 2;
                    let box_left = cx - cap_w / 2 - pad;
                    let box_right = cx + cap_w / 2 + pad;
                    let box_top = rc.top + (cap_top_off - pad).max(0);
                    let box_bottom = rc.top + cap_top_off + cap_h + pad;

                    let inside = pt.x >= box_left
                        && pt.x <= box_right
                        && pt.y >= box_top
                        && pt.y <= box_bottom;

                    if inside && currently_transparent {
                        let cur = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
                        let _ = SetWindowLongPtrW(
                            hwnd,
                            GWL_EXSTYLE,
                            cur & !(WS_EX_TRANSPARENT.0 as isize),
                        );
                        currently_transparent = false;
                    } else if !inside && !currently_transparent {
                        let cur = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
                        let _ = SetWindowLongPtrW(
                            hwnd,
                            GWL_EXSTYLE,
                            cur | (WS_EX_TRANSPARENT.0 as isize),
                        );
                        currently_transparent = true;
                    }

                    if inside != cursor_inside_prev {
                        cursor_inside_prev = inside;
                        let _ = app_hit.emit_to(
                            "island",
                            "island://hover",
                            serde_json::json!({ "inside": inside }),
                        );
                    }

                    // Outside click auto-collapses open drawer/command bar just like macOS/iOS popovers
                    let lbutton_down = ((GetAsyncKeyState(0x01) as u16) & 0x8000) != 0;
                    if lbutton_down && !mouse_down_prev && !inside && hb.pinned_open.load(Ordering::Relaxed) {
                        let _ = app_hit.emit_to("island", "island://outside-click", serde_json::json!({}));
                    }
                    mouse_down_prev = lbutton_down;
                }
            }
        })
        .expect("failed to spawn hit-test thread");

    thread::Builder::new()
        .name("yu-island-hotkey".into())
        .spawn(move || unsafe {
            let hotkey_id: i32 = 0x5955;
            // Alt + Space toggles Dynamic Island command bar from anywhere
            if RegisterHotKey(None, hotkey_id, MOD_ALT | MOD_NOREPEAT, 0x20).is_err() {
                return;
            }
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                if msg.message == WM_HOTKEY && (msg.wParam.0 as i32) == hotkey_id {
                    focus_island_window(island_hwnd);
                    let _ = app.emit_to("island", "island://toggle-command", serde_json::json!({}));
                }
            }
            let _ = UnregisterHotKey(None, hotkey_id);
        })
        .expect("failed to spawn hotkey thread");
}
