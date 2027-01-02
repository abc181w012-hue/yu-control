use std::collections::HashMap;
use std::env;
use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use tauri::{AppHandle, Emitter};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, COLORREF, ERROR_ALREADY_EXISTS, HANDLE, HWND, LPARAM, LRESULT,
    POINT, RECT, WPARAM,
};
use windows::Win32::Graphics::Dwm::{
    DwmExtendFrameIntoClientArea, DwmSetWindowAttribute, DWMWCP_DONOTROUND, DWMWA_BORDER_COLOR,
    DWMWA_CAPTION_COLOR, DWMWA_COLOR_NONE, DWMWA_WINDOW_CORNER_PREFERENCE,
};
use windows::Win32::UI::Controls::MARGINS;
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, RegisterHotKey, UnregisterHotKey, MOD_ALT, MOD_NOREPEAT,
};
use windows::Win32::UI::Shell::{IsUserAnAdmin, ShellExecuteW};
use windows::Win32::System::Threading::CreateMutexW;
use windows::Win32::UI::WindowsAndMessaging::{
    CallWindowProcW, FindWindowW, GetCursorPos, GetForegroundWindow, GetMessageW, GetSystemMetrics,
    GetWindowLongPtrW, GetWindowRect, GetWindowTextW, SetForegroundWindow,
    SetLayeredWindowAttributes, SetWindowDisplayAffinity, SetWindowLongPtrW, SetWindowPos,
    SetWindowTextW, ShowWindow, GWLP_WNDPROC, GWL_EXSTYLE, GWL_STYLE, HWND_TOPMOST, LWA_ALPHA, MSG,
    SM_CXSCREEN, SM_CXVIRTUALSCREEN, SM_CYSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SW_SHOW,
    SW_SHOWNOACTIVATE, WDA_EXCLUDEFROMCAPTURE, WDA_NONE, WM_ERASEBKGND, WM_HOTKEY, WM_NCACTIVATE,
    WM_NCCALCSIZE, WM_NCPAINT, WNDPROC, WS_BORDER, WS_CAPTION, WS_DLGFRAME, WS_EX_APPWINDOW,
    WS_EX_CLIENTEDGE, WS_EX_DLGMODALFRAME, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_STATICEDGE,
    WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_EX_WINDOWEDGE, WS_MAXIMIZEBOX,
    WS_MINIMIZEBOX, WS_POPUP, WS_SYSMENU, WS_THICKFRAME,
};

static ORIG_WNDPROCS: OnceLock<Mutex<HashMap<isize, isize>>> = OnceLock::new();

mod win32_ffi {
    use core::ffi::c_void;

    #[link(name = "user32")]
    extern "system" {
        pub fn IsWindow(hwnd: *mut c_void) -> i32;
        pub fn SetPropW(hwnd: *mut c_void, lp_string: *const u16, h_data: *mut c_void) -> i32;
        pub fn SetWindowDisplayAffinity(hwnd: *mut c_void, dw_affinity: u32) -> i32;
        pub fn SystemParametersInfoW(
            ui_action: u32,
            ui_param: u32,
            pv_param: *mut c_void,
            f_win_ini: u32,
        ) -> i32;
    }
}

unsafe extern "system" fn frameless_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_NCCALCSIZE if wparam.0 != 0 => return LRESULT(0),
        WM_NCPAINT => return LRESULT(0),
        WM_NCACTIVATE => return LRESULT(1),
        WM_ERASEBKGND => return LRESULT(1),
        _ => {}
    }
    let key = hwnd.0 as isize;
    let orig = ORIG_WNDPROCS
        .get()
        .and_then(|m| m.lock().ok())
        .and_then(|map| map.get(&key).copied());
    if let Some(prev) = orig {
        let prev_proc: WNDPROC = Some(core::mem::transmute::<
            isize,
            unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT,
        >(prev));
        return CallWindowProcW(prev_proc, hwnd, msg, wparam, lparam);
    }
    LRESULT(0)
}

fn install_frameless_subclass(hwnd: HWND) {
    let key = hwnd.0 as isize;
    let map = ORIG_WNDPROCS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = map.lock() {
        if guard.contains_key(&key) {
            return;
        }
        unsafe {
            let prev = SetWindowLongPtrW(
                hwnd,
                GWLP_WNDPROC,
                frameless_wndproc as *const () as isize,
            );
            if prev != 0 {
                guard.insert(key, prev);
            }
        }
    }
}

pub const ISLAND_STAGE_WIDTH: i32 = 600;
pub const ISLAND_STAGE_HEIGHT: i32 = 600;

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

pub struct SingleInstanceGuard {
    handle: HANDLE,
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        if !self.handle.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

pub fn acquire_single_instance() -> Option<SingleInstanceGuard> {
    unsafe {
        let handle = match CreateMutexW(None, false, w!("Local\\YuControlDynamicIslandSingleInstance")) {
            Ok(h) => h,
            Err(_) => return None,
        };
        if GetLastError() == ERROR_ALREADY_EXISTS {
            let _ = CloseHandle(handle);
            if let Ok(existing) = FindWindowW(None, w!("yu-control")) {
                if !existing.0.is_null() {
                    let _ = ShowWindow(existing, SW_SHOW);
                    let _ = SetForegroundWindow(existing);
                }
            }
            return None;
        }
        Some(SingleInstanceGuard { handle })
    }
}

pub fn is_elevated_admin() -> bool {
    unsafe { IsUserAnAdmin().as_bool() }
}

pub fn foreground_window_hwnd() -> isize {
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.0.is_null() {
            0
        } else {
            hwnd.0 as isize
        }
    }
}

pub fn foreground_window_title() -> String {
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.0.is_null() {
            return String::new();
        }
        let mut buf = [0u16; 256];
        let len = GetWindowTextW(hwnd, &mut buf);
        if len <= 0 {
            return String::new();
        }
        String::from_utf16_lossy(&buf[..len as usize])
            .trim()
            .to_string()
    }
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
    install_frameless_subclass(hwnd);
    unsafe {
        // 清空窗口标题字符串，彻底避免经典 GDI 标题栏文字露出
        let _ = SetWindowTextW(hwnd, w!(""));
        // 剥离标准窗口标题栏与边框样式并切为 WS_POPUP，避免系统画出外框或标题栏
        let cur_style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let strip_style = (WS_CAPTION.0
            | WS_THICKFRAME.0
            | WS_BORDER.0
            | WS_DLGFRAME.0
            | WS_SYSMENU.0
            | WS_MINIMIZEBOX.0
            | WS_MAXIMIZEBOX.0) as isize;
        let next_style = (cur_style & !strip_style) | (WS_POPUP.0 as isize);
        let _ = SetWindowLongPtrW(hwnd, GWL_STYLE, next_style);

        // 禁用 Windows 11 默认系统圆角、1px 边框色与标题栏色，并全窗延伸 DWM 透明帧消除顶部 1px 分界线
        let corner: i32 = DWMWCP_DONOTROUND.0;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            &corner as *const i32 as *const core::ffi::c_void,
            core::mem::size_of::<i32>() as u32,
        );
        let color_none: u32 = DWMWA_COLOR_NONE;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR,
            &color_none as *const u32 as *const core::ffi::c_void,
            core::mem::size_of::<u32>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_CAPTION_COLOR,
            &color_none as *const u32 as *const core::ffi::c_void,
            core::mem::size_of::<u32>() as u32,
        );
        // Windows 11 上 DwmExtendFrameIntoClientArea(-1) 会在无边框窗口顶部绘制 1px 亮色玻璃线，
        // Tauri 2 transparent(true) 使用 DirectComposition 合成透明通道，传 0 边距即可彻底消除顶边线。
        let margins = MARGINS {
            cxLeftWidth: 0,
            cxRightWidth: 0,
            cyTopHeight: 0,
            cyBottomHeight: 0,
        };
        let _ = DwmExtendFrameIntoClientArea(hwnd, &margins);

        let cur = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let strip_ex = (WS_EX_APPWINDOW.0
            | WS_EX_WINDOWEDGE.0
            | WS_EX_CLIENTEDGE.0
            | WS_EX_DLGMODALFRAME.0
            | WS_EX_STATICEDGE.0) as isize;
        let mut next = (cur & !strip_ex)
            | (WS_EX_TOOLWINDOW.0 as isize)
            | (WS_EX_TOPMOST.0 as isize)
            | (WS_EX_LAYERED.0 as isize);
        if permanent_click_through {
            next |= (WS_EX_TRANSPARENT.0 as isize) | (WS_EX_NOACTIVATE.0 as isize);
        } else {
            // 胶囊外区域保持点击穿透，由 60Hz hit-test 线程动态切换 WS_EX_TRANSPARENT
            next |= WS_EX_TRANSPARENT.0 as isize;
        }
        let _ = SetWindowLongPtrW(hwnd, GWL_EXSTYLE, next);
        // 初始化分层窗口全局不透明度为 255，防止 DWM 将未初始化的 WS_EX_LAYERED 窗体合成为全透明不可见
        let _ = SetLayeredWindowAttributes(hwnd, COLORREF(0), 255, LWA_ALPHA);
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
    let _ = apply_non_rude_and_stealth_affinity(raw_hwnd, stealth);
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

/// Idempotently tag an overlay/Dynamic Island window with `NonRudeHWND = HANDLE(1)` (preventing
/// Windows Explorer from treating a topmost popup as fullscreen and suppressing the taskbar/toasts,
/// inspired by `trycua/cua` `overlay/layered.rs`) and apply `WDA_EXCLUDEFROMCAPTURE` (`0x00000011`)
/// so agent screen captures never observe the island's own UI bubble.
pub fn apply_non_rude_and_stealth_affinity(hwnd: isize, exclude_from_capture: bool) -> bool {
    const WDA_EXCLUDE_FROM_CAPTURE_RAW: u32 = 0x0000_0011;
    if hwnd == 0 {
        return false;
    }
    let raw_ptr = hwnd as *mut core::ffi::c_void;
    unsafe {
        if win32_ffi::IsWindow(raw_ptr) == 0 {
            return false;
        }
        let prop_ok = win32_ffi::SetPropW(
            raw_ptr,
            w!("NonRudeHWND").0,
            std::ptr::dangling_mut::<core::ffi::c_void>(),
        ) != 0;
        let affinity = if exclude_from_capture {
            WDA_EXCLUDE_FROM_CAPTURE_RAW
        } else {
            0
        };
        let affinity_ok = win32_ffi::SetWindowDisplayAffinity(raw_ptr, affinity) != 0;
        prop_ok && affinity_ok
    }
}

/// Force Windows to reload default system cursors (`SPI_SETCURSORS = 0x0057`),
/// recovering from hidden or custom cursor states on exit/crash (inspired by `divemakeup` `cursor_guardian_windows.go`).
#[allow(dead_code)]
pub fn restore_system_cursors_watchdog() -> bool {
    const SPI_SETCURSORS: u32 = 0x0057;
    unsafe {
        win32_ffi::SystemParametersInfoW(SPI_SETCURSORS, 0, core::ptr::null_mut(), 0) != 0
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
    task_busy: Arc<AtomicBool>,
    on_double_esc: Arc<dyn Fn() + Send + Sync + 'static>,
    on_user_takeover: Arc<dyn Fn(&'static str) + Send + Sync + 'static>,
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
            let mut rbutton_down_prev = false;
            let mut prev_cursor: Option<(i32, i32)> = None;
            let mut last_takeover_at: Option<Instant> = None;
            let mut prev_kbd_down = [false; 256];
            // Physical keyboard VKs monitored for human takeover (excludes mouse buttons 0x01..0x06)
            const TAKEOVER_KBD_VKS: &[i32] = &[
                0x08, 0x09, 0x0D, 0x10, 0x11, 0x12, 0x1B, 0x20, 0x21, 0x22, 0x23, 0x24,
                0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E,
                0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
                0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D,
                0x4E, 0x4F, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A,
                0x5B, 0x5C, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x7B,
            ];
            let mut last_esc_down = false;
            let mut last_esc_at: Option<Instant> = None;
            let mut cached_scale = window_dpi_scale(island_hwnd);
            let mut last_dpi_refresh = Instant::now();
            let mut next_sleep_ms: u64 = 16;

            loop {
                thread::sleep(Duration::from_millis(next_sleep_ms));
                unsafe {
                    if win32_ffi::IsWindow(hwnd.0) == 0 {
                        break;
                    }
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
                    if last_dpi_refresh.elapsed() >= Duration::from_millis(500) {
                        cached_scale = window_dpi_scale(island_hwnd);
                        last_dpi_refresh = Instant::now();
                    }
                    let scale = cached_scale;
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

                    let ai_busy_injecting = crate::win_input::is_ai_injecting();
                    if !ai_busy_injecting {
                        if prev_cursor.is_some_and(|(px, py)| (pt.x - px).abs() + (pt.y - py).abs() >= 4) {
                            crate::win_input::note_user_pointer_motion();
                        }
                        prev_cursor = Some((pt.x, pt.y));
                    }

                    // Outside click auto-collapses open drawer/command bar just like macOS/iOS popovers
                    let lbutton_down = ((GetAsyncKeyState(0x01) as u16) & 0x8000) != 0;
                    let rbutton_down = ((GetAsyncKeyState(0x02) as u16) & 0x8000) != 0;
                    let l_edge = lbutton_down && !mouse_down_prev;
                    let r_edge = rbutton_down && !rbutton_down_prev;
                    if l_edge && !inside && hb.pinned_open.load(Ordering::Relaxed) {
                        let _ = app_hit.emit_to("island", "island://outside-click", serde_json::json!({}));
                    }
                    let busy_now = task_busy.load(Ordering::Relaxed);
                    // Instant user takeover: physical mouse click outside island while AI is executing
                    if (l_edge || r_edge)
                        && crate::win_input::evaluate_physical_takeover(
                            crate::win_input::TakeoverTouch::Button,
                            0x01,
                            0,
                            ai_busy_injecting,
                            inside,
                            busy_now,
                        )
                        .is_some()
                    {
                        let _ = crate::win_input::trigger_human_takeover("鼠标点击");
                        let cooled = last_takeover_at
                            .is_none_or(|t| t.elapsed() >= Duration::from_millis(800));
                        if cooled {
                            last_takeover_at = Some(Instant::now());
                            on_user_takeover("鼠标点击");
                        }
                    }
                    // 仅在 AI 有活跃任务时轮询 60 个接管虚拟键，空闲态每秒节省 ~3750 次系统调用
                    if busy_now {
                        let alt_down = ((GetAsyncKeyState(0x12) as u16) & 0x8000) != 0;
                        let mut kbd_takeover_vk: Option<u16> = None;
                        for &vk in TAKEOVER_KBD_VKS {
                            let down = ((GetAsyncKeyState(vk) as u16) & 0x8000) != 0;
                            let edge = down && !prev_kbd_down[vk as usize];
                            prev_kbd_down[vk as usize] = down;
                            if edge && !(vk == 0x20 && alt_down) {
                                kbd_takeover_vk = Some(vk as u16);
                            }
                        }
                        if let Some(vk) = kbd_takeover_vk {
                            if crate::win_input::evaluate_physical_takeover(
                                crate::win_input::TakeoverTouch::Key,
                                vk,
                                0,
                                ai_busy_injecting,
                                false,
                                busy_now,
                            )
                            .is_some()
                            {
                                let _ = crate::win_input::trigger_human_takeover("键盘按键");
                                let cooled = last_takeover_at
                                    .is_none_or(|t| t.elapsed() >= Duration::from_millis(800));
                                if cooled {
                                    last_takeover_at = Some(Instant::now());
                                    on_user_takeover("键盘按键");
                                }
                            }
                        }
                    } else {
                        prev_kbd_down.fill(false);
                    }
                    mouse_down_prev = lbutton_down;
                    rbutton_down_prev = rbutton_down;

                    let near_island = pt.x >= (box_left - 120)
                        && pt.x <= (box_right + 120)
                        && pt.y >= (box_top - 80)
                        && pt.y <= (box_bottom + 120);
                    next_sleep_ms = if busy_now
                        || inside
                        || near_island
                        || hb.pinned_open.load(Ordering::Relaxed)
                        || last_esc_at.is_some_and(|t| t.elapsed() < Duration::from_millis(450))
                    {
                        16
                    } else {
                        48
                    };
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

#[cfg(test)]
mod tests {
    use super::apply_non_rude_and_stealth_affinity;

    #[test]
    fn non_rude_and_stealth_affinity_rejects_invalid_zero_hwnd_safely() {
        assert!(!apply_non_rude_and_stealth_affinity(0, true));
        assert!(!apply_non_rude_and_stealth_affinity(0, false));
    }
}
