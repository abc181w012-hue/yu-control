use std::collections::{HashSet, VecDeque};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;
use windows::Win32::Foundation::{CloseHandle, HWND, RECT};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
    COINIT_APARTMENTTHREADED, COINIT_MULTITHREADED,
};
use windows::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, IUIAutomation, IUIAutomationCacheRequest, IUIAutomationCondition,
    IUIAutomationElement, IUIAutomationTreeWalker, TreeScope_Children, UIA_ButtonControlTypeId,
    UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId, UIA_EditControlTypeId,
    UIA_HyperlinkControlTypeId, UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId,
    UIA_RadioButtonControlTypeId, UIA_SplitButtonControlTypeId, UIA_TabItemControlTypeId,
    UIA_TreeItemControlTypeId, UIA_CONTROLTYPE_ID, UIA_PROPERTY_ID,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, GetWindowRect, GetWindowTextW, GetWindowThreadProcessId,
};

use crate::win_input::FrameMapping;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowMetaKey {
    pub hwnd: isize,
    pub rect: (i32, i32, i32, i32),
    pub title: String,
    pub frame_w: u32,
    pub frame_h: u32,
}

#[derive(Debug, Clone)]
struct UiaCacheSlot {
    key: WindowMetaKey,
    anchors: Vec<UiaElementAnchor>,
    captured_at: Instant,
}

pub struct UiaTreeCache {
    slot: Mutex<Option<UiaCacheSlot>>,
    ttl: Duration,
}

impl UiaTreeCache {
    pub fn new(ttl_ms: u64) -> Self {
        Self {
            slot: Mutex::new(None),
            ttl: Duration::from_millis(ttl_ms),
        }
    }

    pub fn get(&self, key: &WindowMetaKey) -> Option<Vec<UiaElementAnchor>> {
        let guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.as_ref()?;
        if entry.key == *key && entry.captured_at.elapsed() <= self.ttl {
            Some(entry.anchors.clone())
        } else {
            None
        }
    }

    pub fn put(&self, key: WindowMetaKey, anchors: Vec<UiaElementAnchor>) {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(UiaCacheSlot {
            key,
            anchors,
            captured_at: Instant::now(),
        });
    }

    pub fn invalidate(&self) {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }
}

static GLOBAL_UIA_CACHE: OnceLock<UiaTreeCache> = OnceLock::new();

fn global_uia_cache() -> &'static UiaTreeCache {
    GLOBAL_UIA_CACHE.get_or_init(|| UiaTreeCache::new(900))
}

/// Explicitly invalidate cached UIA coordinates after any mutating desktop action.
pub fn invalidate_uia_cache() {
    global_uia_cache().invalidate();
}

/// Lightweight (<0.2ms) foreground window metadata probe used for UIA cache key validation.
pub fn capture_foreground_window_meta(mapping: FrameMapping) -> Option<WindowMetaKey> {
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.0.is_null() {
            return None;
        }
        let mut rc = RECT::default();
        let _ = GetWindowRect(hwnd, &mut rc);
        let mut buf = [0u16; 256];
        let len = GetWindowTextW(hwnd, &mut buf) as usize;
        let title = String::from_utf16_lossy(&buf[..len.min(buf.len())])
            .trim()
            .to_string();
        Some(WindowMetaKey {
            hwnd: hwnd.0 as isize,
            rect: (rc.left, rc.top, rc.right, rc.bottom),
            title,
            frame_w: mapping.frame_w,
            frame_h: mapping.frame_h,
        })
    }
}

/// Metadata-first cached UIA capture: reuses controls only when foreground HWND, window rect,
/// title, and frame dimensions all match within TTL; invalidates automatically on any change.
pub fn capture_foreground_uia_anchors_cached(
    mapping: FrameMapping,
    max_elements: usize,
    timeout_ms: u64,
) -> (Vec<UiaElementAnchor>, bool) {
    if let Some(meta) = capture_foreground_window_meta(mapping) {
        if let Some(hit) = global_uia_cache().get(&meta) {
            return (hit, true);
        }
        let fresh = capture_foreground_uia_anchors(mapping, max_elements, timeout_ms);
        global_uia_cache().put(meta, fresh.clone());
        return (fresh, false);
    }
    (capture_foreground_uia_anchors(mapping, max_elements, timeout_ms), false)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UiaElementAnchor {
    pub id: usize,
    pub role: &'static str,
    pub name: String,
    pub cx: i32,
    pub cy: i32,
}

#[allow(dead_code)]
pub type UiaAnchor = UiaElementAnchor;

/// Bounded UIA tree-walk budget (inspired by `CursorTouch/Windows-MCP`): caps element collection
/// and wall-clock traversal time so huge virtual lists or deep Electron trees truncate cleanly.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct UiaTraversalBudget {
    pub max_elements: usize,
    pub deadline: Instant,
}

#[allow(dead_code)]
impl UiaTraversalBudget {
    pub const DEFAULT_MAX_ELEMENTS: usize = 240;
    pub const DEFAULT_TIMEOUT_MS: u64 = 1200;

    pub fn new(max_elements: usize, timeout_ms: u64) -> Self {
        Self {
            max_elements: max_elements.clamp(1, Self::DEFAULT_MAX_ELEMENTS),
            deadline: Instant::now()
                + Duration::from_millis(timeout_ms.clamp(20, Self::DEFAULT_TIMEOUT_MS)),
        }
    }
}

impl Default for UiaTraversalBudget {
    fn default() -> Self {
        Self {
            max_elements: Self::DEFAULT_MAX_ELEMENTS,
            deadline: Instant::now() + Duration::from_millis(Self::DEFAULT_TIMEOUT_MS),
        }
    }
}

/// Pure viewport intersection helper (`(left, top, right, bottom)`).
/// Returns `None` when the intersection width or height is `<= 2`, preventing scrolled-out
/// controls that degenerate to `(0, 0)` or 1px slivers from being clicked by mistake.
#[allow(dead_code)]
pub fn intersect_rect(
    a: (i32, i32, i32, i32),
    b: (i32, i32, i32, i32),
) -> Option<(i32, i32, i32, i32)> {
    let left = a.0.max(b.0);
    let top = a.1.max(b.1);
    let right = a.2.min(b.2);
    let bottom = a.3.min(b.3);
    let w = i64::from(right) - i64::from(left);
    let h = i64::from(bottom) - i64::from(top);
    if w <= 2 || h <= 2 {
        None
    } else {
        Some((left, top, right, bottom))
    }
}

#[allow(non_upper_case_globals)]
fn interactive_role(ct: UIA_CONTROLTYPE_ID) -> Option<&'static str> {
    match ct {
        UIA_ButtonControlTypeId => Some("Button"),
        UIA_EditControlTypeId => Some("Edit"),
        UIA_MenuItemControlTypeId => Some("MenuItem"),
        UIA_TabItemControlTypeId => Some("Tab"),
        UIA_ListItemControlTypeId => Some("ListItem"),
        UIA_HyperlinkControlTypeId => Some("Link"),
        UIA_CheckBoxControlTypeId => Some("CheckBox"),
        UIA_RadioButtonControlTypeId => Some("Radio"),
        UIA_ComboBoxControlTypeId => Some("ComboBox"),
        UIA_TreeItemControlTypeId => Some("TreeItem"),
        UIA_SplitButtonControlTypeId => Some("SplitButton"),
        _ => None,
    }
}

pub fn map_screen_point_to_frame(px: f64, py: f64, mapping: FrameMapping) -> Option<(i32, i32)> {
    let bw = mapping.bounds_w.max(1) as f64;
    let bh = mapping.bounds_h.max(1) as f64;
    let nx = (px - mapping.bounds_x as f64) / bw;
    let ny = (py - mapping.bounds_y as f64) / bh;
    if !(0.0..=1.0).contains(&nx) || !(0.0..=1.0).contains(&ny) {
        return None;
    }
    let fx = (nx * mapping.frame_w.max(1) as f64).round() as i32;
    let fy = (ny * mapping.frame_h.max(1) as f64).round() as i32;
    Some((fx, fy))
}

pub fn capture_foreground_uia_anchors(
    mapping: FrameMapping,
    max_elements: usize,
    timeout_ms: u64,
) -> Vec<UiaElementAnchor> {
    capture_foreground_uia_anchors_with_budget(
        mapping,
        UiaTraversalBudget::new(max_elements, timeout_ms),
    )
}

/// RAII COM 套间守卫：仅当 CoInitializeEx 返回 S_OK / S_FALSE（新增了本线程引用计数）时配对释放，
/// 避免在已处于另一套间模式的池线程上误调 CoUninitialize 或泄漏引用计数。
pub struct ComGuard {
    should_uninit: bool,
}

impl ComGuard {
    pub fn init_mta() -> Self {
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        Self {
            should_uninit: hr.is_ok(),
        }
    }

    pub fn init_sta() -> Self {
        let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        Self {
            should_uninit: hr.is_ok(),
        }
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.should_uninit {
            unsafe {
                CoUninitialize();
            }
        }
    }
}

struct UiaWorkerJob {
    hwnd: isize,
    mapping: FrameMapping,
    budget: UiaTraversalBudget,
    reply_tx: SyncSender<Vec<UiaElementAnchor>>,
}

static GLOBAL_UIA_WORKER_TX: OnceLock<SyncSender<UiaWorkerJob>> = OnceLock::new();

fn global_uia_worker() -> Option<&'static SyncSender<UiaWorkerJob>> {
    Some(GLOBAL_UIA_WORKER_TX.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<UiaWorkerJob>(8);
        let _ = thread::Builder::new()
            .name("yu-uia-cache-worker".into())
            .spawn(move || unsafe {
                let _com = ComGuard::init_mta();
                let uia_opt: Option<IUIAutomation> =
                    CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok();
                let cache_bundle = uia_opt.as_ref().and_then(|uia| {
                    let req = uia.CreateCacheRequest().ok()?;
                    // 批量预缓存 BoundingRectangle(30001), ControlType(30003), Name(30005), IsEnabled(30010), IsOffscreen(30022)
                    for pid in [30001i32, 30003, 30005, 30010, 30022] {
                        let _ = req.AddProperty(UIA_PROPERTY_ID(pid));
                    }
                    if let Ok(ctrl_cond) = uia.ControlViewCondition() {
                        let _ = req.SetTreeFilter(&ctrl_cond);
                    }
                    let true_cond = uia.CreateTrueCondition().ok()?;
                    let walker = uia.ControlViewWalker().ok()?;
                    Some((req, true_cond, walker))
                });

                while let Ok(job) = rx.recv() {
                    let anchors = match (&uia_opt, &cache_bundle) {
                        (Some(uia), Some((cache_req, true_cond, walker))) => {
                            collect_uia_anchors_build_cache(
                                uia,
                                cache_req,
                                true_cond,
                                walker,
                                job.hwnd,
                                job.mapping,
                                job.budget,
                            )
                        }
                        _ => Vec::new(),
                    };
                    let _ = job.reply_tx.try_send(anchors);
                }
            });
        tx
    }))
}

unsafe fn collect_uia_anchors_build_cache(
    uia: &IUIAutomation,
    cache_req: &IUIAutomationCacheRequest,
    true_cond: &IUIAutomationCondition,
    walker: &IUIAutomationTreeWalker,
    hwnd_raw: isize,
    mapping: FrameMapping,
    budget: UiaTraversalBudget,
) -> Vec<UiaElementAnchor> {
    let deadline = budget.deadline;
    if Instant::now() >= deadline {
        return Vec::new();
    }
    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    if hwnd.0.is_null() || IsWindow(hwnd.0) == 0 || IsHungAppWindow(hwnd.0) != 0 {
        return Vec::new();
    }

    let limit = budget
        .max_elements
        .clamp(1, UiaTraversalBudget::DEFAULT_MAX_ELEMENTS);
    let max_visited = limit.saturating_mul(10).max(520);
    let max_depth: u8 = 18;
    let max_siblings: usize = if limit > 64 { 120 } else { 60 };

    let screen_rect = (
        mapping.bounds_x,
        mapping.bounds_y,
        mapping.bounds_x.saturating_add(mapping.bounds_w.max(1)),
        mapping.bounds_y.saturating_add(mapping.bounds_h.max(1)),
    );
    let mut win_rc = RECT::default();
    let _ = GetWindowRect(hwnd, &mut win_rc);
    let has_win_rect = win_rc.right > win_rc.left && win_rc.bottom > win_rc.top;
    let viewport_rect = if has_win_rect {
        match intersect_rect(
            (win_rc.left, win_rc.top, win_rc.right, win_rc.bottom),
            screen_rect,
        ) {
            Some(vp) => vp,
            None => return Vec::new(),
        }
    } else {
        screen_rect
    };

    let Ok(root) = uia
        .ElementFromHandleBuildCache(hwnd, cache_req)
        .or_else(|_| uia.ElementFromHandle(hwnd))
    else {
        return Vec::new();
    };

    let mut queue: VecDeque<(IUIAutomationElement, u8)> = VecDeque::new();
    queue.push_back((root, 0));
    let mut visited: usize = 0;
    let mut raw_items: Vec<(i32, i32, &'static str, String)> = Vec::new();

    while let Some((elem, depth)) = queue.pop_front() {
        if visited >= max_visited
            || raw_items.len() >= limit.saturating_add(16)
            || Instant::now() >= deadline
        {
            break;
        }
        visited += 1;

        let mut prune_subtree = false;
        if depth > 0 {
            let offscreen = elem
                .CachedIsOffscreen()
                .or_else(|_| elem.CurrentIsOffscreen())
                .map(|b| b.as_bool())
                .unwrap_or(false);
            let enabled = elem
                .CachedIsEnabled()
                .or_else(|_| elem.CurrentIsEnabled())
                .map(|b| b.as_bool())
                .unwrap_or(true);
            let elem_rc = elem
                .CachedBoundingRectangle()
                .or_else(|_| elem.CurrentBoundingRectangle())
                .ok();
            // 视锥剪枝：深层容器具有非空包围盒但完全落在屏幕外时，跳过整棵不可见 DOM 子树
            if depth >= 3 {
                if let Some(rc) = elem_rc {
                    if (rc.right > rc.left && rc.bottom > rc.top)
                        && intersect_rect((rc.left, rc.top, rc.right, rc.bottom), screen_rect)
                            .is_none()
                    {
                        prune_subtree = true;
                    }
                }
            }
            if !offscreen && enabled && !prune_subtree {
                if let Ok(ct) = elem
                    .CachedControlType()
                    .or_else(|_| elem.CurrentControlType())
                {
                    if let Some(role) = interactive_role(ct) {
                        if let Some(rc) = elem_rc {
                            let w = rc.right - rc.left;
                            let h = rc.bottom - rc.top;
                            let clip_bounds = if role == "MenuItem" {
                                screen_rect
                            } else {
                                viewport_rect
                            };
                            if w >= 8 && h >= 8 {
                                if let Some(vis) =
                                    intersect_rect((rc.left, rc.top, rc.right, rc.bottom), clip_bounds)
                                {
                                    if (vis.2 - vis.0) >= 6 && (vis.3 - vis.1) >= 6 {
                                        let cx_scr = (vis.0 + vis.2) as f64 * 0.5;
                                        let cy_scr = (vis.1 + vis.3) as f64 * 0.5;
                                        if let Some((fx, fy)) =
                                            map_screen_point_to_frame(cx_scr, cy_scr, mapping)
                                        {
                                            let name = elem
                                                .CachedName()
                                                .or_else(|_| elem.CurrentName())
                                                .map(|b| b.to_string().trim().to_string())
                                                .unwrap_or_default();
                                            if !name.is_empty() || role == "Edit" {
                                                raw_items.push((fy, fx, role, name));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if !prune_subtree && depth < max_depth && Instant::now() < deadline {
            let mut pushed_any = false;
            if let Ok(children) = elem.FindAllBuildCache(TreeScope_Children, true_cond, cache_req) {
                let count = children.Length().unwrap_or(0).max(0) as usize;
                let take_n = count.min(max_siblings);
                for idx in 0..take_n {
                    if let Ok(child) = children.GetElement(idx as i32) {
                        queue.push_back((child, depth + 1));
                        pushed_any = true;
                    }
                }
            }
            // Chromium / Electron 顶层 HWND 跨子窗口宿主桥接时 FindAll(Children) 可能为空，回退 BuildCache Walker 穿透
            if !pushed_any && depth <= 3 {
                if let Ok(mut child) = walker.GetFirstChildElementBuildCache(&elem, cache_req) {
                    let mut siblings = 0usize;
                    while siblings < max_siblings && Instant::now() < deadline {
                        siblings += 1;
                        let next_res = walker.GetNextSiblingElementBuildCache(&child, cache_req);
                        queue.push_back((child, depth + 1));
                        match next_res {
                            Ok(n) => child = n,
                            Err(_) => break,
                        }
                    }
                }
            }
        }
    }

    raw_items.sort_by_key(|it| (it.0 / 16, it.1));
    raw_items
        .into_iter()
        .take(limit)
        .enumerate()
        .map(|(idx, (cy, cx, role, name))| UiaElementAnchor {
            id: idx + 1,
            role,
            name,
            cx,
            cy,
        })
        .collect()
}

pub fn capture_foreground_uia_anchors_with_budget(
    mapping: FrameMapping,
    budget: UiaTraversalBudget,
) -> Vec<UiaElementAnchor> {
    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.0.is_null() || unsafe { IsHungAppWindow(hwnd.0) } != 0 {
        return Vec::new();
    }
    let wait_dur = budget
        .deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(5));
    let Some(worker_tx) = global_uia_worker() else {
        return Vec::new();
    };
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let job = UiaWorkerJob {
        hwnd: hwnd.0 as isize,
        mapping,
        budget,
        reply_tx,
    };
    if worker_tx.try_send(job).is_err() {
        return Vec::new();
    }
    reply_rx.recv_timeout(wait_dur).unwrap_or_default()
}

#[allow(dead_code)]
pub fn format_uia_context(anchors: &[UiaElementAnchor]) -> String {
    if anchors.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "Windows Native Rust UIA controls (centers mapped to this screenshot; click @(X,Y) directly):\n",
    );
    for a in anchors {
        let clean = a.name.replace('\n', " ").replace('"', "'");
        let clipped: String = clean.chars().take(36).collect();
        out.push_str(&format!("[U{}] {} \"{}\" @({},{})\n", a.id, a.role, clipped, a.cx, a.cy));
    }
    out
}

#[allow(dead_code)]
pub fn uia_anchor_signature(anchor: &UiaAnchor) -> String {
    format!("{}|{}", anchor.role, anchor.name.trim())
}

/// Cross-frame UIA diff serializer (inspired by `browser-use` `ax.py`):
/// computes a stable `role|name` signature for each anchor, marks newly appeared controls with a
/// leading `*` before their `@uN` handle (when `prev_sigs` is non-empty), and returns the
/// formatted context alongside the current frame's signature set.
#[allow(dead_code)]
pub fn format_uia_context_with_diff(
    anchors: &[UiaAnchor],
    prev_sigs: &HashSet<String>,
) -> (String, HashSet<String>) {
    let mut curr_sigs = HashSet::with_capacity(anchors.len());
    if anchors.is_empty() {
        return (String::new(), curr_sigs);
    }
    let mut out = String::from(
        "Windows Native Rust UIA controls (@uN handles, *=new since last frame; click @uN or @(X,Y)):\n",
    );
    let has_prev = !prev_sigs.is_empty();
    for a in anchors {
        let sig = uia_anchor_signature(a);
        let is_new = has_prev && !prev_sigs.contains(&sig);
        curr_sigs.insert(sig);

        let marker = if is_new { "*" } else { "" };
        let clean = a.name.replace('\n', " ").replace('"', "'");
        let clipped: String = clean.chars().take(36).collect();
        out.push_str(&format!(
            "{marker}@u{} {} \"{}\" @({},{})\n",
            a.id, a.role, clipped, a.cx, a.cy
        ));
    }
    (out, curr_sigs)
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct RawFileTime {
    low: u32,
    high: u32,
}

#[link(name = "user32")]
extern "system" {
    fn IsWindow(hwnd: *mut core::ffi::c_void) -> i32;
    fn IsHungAppWindow(hwnd: *mut core::ffi::c_void) -> i32;
}

#[link(name = "kernel32")]
extern "system" {
    fn GetProcessTimes(
        h_process: *mut core::ffi::c_void,
        lp_creation_time: *mut RawFileTime,
        lp_exit_time: *mut RawFileTime,
        lp_kernel_time: *mut RawFileTime,
        lp_user_time: *mut RawFileTime,
    ) -> i32;
}

/// Window Identity Sandwich capture (inspired by `vercel-labs/agent-desktop`):
/// validates `IsWindow` + `GetWindowThreadProcessId` and folds in the target process creation
/// timestamp when accessible, preventing stale inputs against closed or recycled HWNDs/PIDs.
#[allow(dead_code)]
pub fn capture_window_identity(hwnd: isize) -> Option<(isize, u64)> {
    if hwnd == 0 {
        return None;
    }
    unsafe {
        if IsWindow(hwnd as *mut core::ffi::c_void) == 0 {
            return None;
        }
        let w = HWND(hwnd as *mut core::ffi::c_void);
        let mut pid: u32 = 0;
        let tid = GetWindowThreadProcessId(w, Some(&mut pid));
        if tid == 0 || pid == 0 {
            return None;
        }
        let mut creation_tag: u64 = 0;
        if let Ok(proc_h) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
            let mut created = RawFileTime::default();
            let mut exited = RawFileTime::default();
            let mut kernel = RawFileTime::default();
            let mut user = RawFileTime::default();
            if GetProcessTimes(
                proc_h.0,
                &mut created,
                &mut exited,
                &mut kernel,
                &mut user,
            ) != 0
            {
                let raw_64 = (u64::from(created.high) << 32) | u64::from(created.low);
                creation_tag = (raw_64 ^ (raw_64 >> 32)) & 0xFFFF_FFFF;
            }
            let _ = CloseHandle(proc_h);
        }
        let fingerprint = (u64::from(pid) << 32) | creation_tag;
        Some((hwnd, fingerprint))
    }
}

/// Verify that a previously captured `(hwnd, fingerprint)` still refers to the exact same live
/// window and owning process instance.
#[allow(dead_code)]
pub fn verify_window_identity(expected: (isize, u64)) -> bool {
    if expected.0 == 0 || expected.1 == 0 {
        return false;
    }
    capture_window_identity(expected.0) == Some(expected)
}

/// R3 (ported from BUADive `settle.rs`, MIT): returns true when UIA text is purely a ticking
/// clock or playback timestamp (`12:34`, `12:34:56`, `1:05 PM`, `04:19 / 12:00`).
#[allow(dead_code)]
pub fn is_clock_like_text(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() || t.len() > 24 {
        return false;
    }
    let stripped = t
        .to_ascii_lowercase()
        .replace("am", "")
        .replace("pm", "")
        .replace(['/', '-'], " ");
    let parts: Vec<&str> = stripped.split_whitespace().collect();
    if parts.is_empty() {
        return false;
    }
    let mut saw_colon = false;
    for part in parts {
        if !part.contains(':') {
            return false;
        }
        saw_colon = true;
        let segs: Vec<&str> = part.split(':').collect();
        if !(2..=3).contains(&segs.len()) {
            return false;
        }
        if segs
            .iter()
            .any(|seg| seg.is_empty() || seg.len() > 2 || !seg.chars().all(|c| c.is_ascii_digit()))
        {
            return false;
        }
    }
    saw_colon
}

/// R3: adaptive UI change detector ignoring ticking clocks on non-interactive text nodes.
#[allow(dead_code)]
pub fn has_meaningful_uia_change(
    prev_title: &str,
    prev_anchors: &[UiaElementAnchor],
    curr_title: &str,
    curr_anchors: &[UiaElementAnchor],
) -> bool {
    if prev_title != curr_title {
        return true;
    }
    let sigs = |items: &[UiaElementAnchor]| -> Vec<String> {
        items
            .iter()
            .filter_map(|a| {
                let interactive = !matches!(a.role, "Text" | "StaticText" | "Image");
                if !interactive && is_clock_like_text(&a.name) {
                    return None;
                }
                Some(format!("{}|{}", a.role, a.name.trim()))
            })
            .collect()
    };
    sigs(prev_anchors) != sigs(curr_anchors)
}

/// Predicate for event/poll-backed UIA Semantic Wait (avoids blind fixed sleeps).
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WaitPredicate {
    Exists { name_contains: String },
    Gone { name_contains: String },
    RoleExists { role: String },
    TextContains(String),
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct WaitCondition {
    pub predicate: WaitPredicate,
    pub timeout_ms: u64,
    pub poll_interval_ms: u64,
    pub expected_revision: u64,
    pub expected_generation: u64,
    pub expected_takeover_epoch: u64,
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemanticWaitOutcome {
    Matched { matched_name: String, elapsed_ms: u64 },
    TimedOut { elapsed_ms: u64 },
    Cancelled,
    TakeoverAborted,
}

#[allow(dead_code)]
fn evaluate_wait_predicate(pred: &WaitPredicate, anchors: &[UiaElementAnchor]) -> Option<String> {
    match pred {
        WaitPredicate::Exists { name_contains } | WaitPredicate::TextContains(name_contains) => {
            let needle = name_contains.to_ascii_lowercase();
            anchors
                .iter()
                .find(|a| a.name.to_ascii_lowercase().contains(&needle))
                .map(|a| a.name.clone())
        }
        WaitPredicate::Gone { name_contains } => {
            let needle = name_contains.to_ascii_lowercase();
            let still_present = anchors
                .iter()
                .any(|a| a.name.to_ascii_lowercase().contains(&needle));
            if !still_present {
                Some(format!("gone:{name_contains}"))
            } else {
                None
            }
        }
        WaitPredicate::RoleExists { role } => {
            let needle = role.to_ascii_lowercase();
            anchors
                .iter()
                .find(|a| a.role.to_ascii_lowercase() == needle)
                .map(|a| a.name.clone())
        }
    }
}

/// Cancellable, takeover-aware Semantic Wait with bounded timeout (never assumes success on timeout).
#[allow(dead_code)]
pub fn semantic_wait_with_probe<T, P>(
    cond: &WaitCondition,
    ctrl: &crate::rust_brain::TaskRevisionController,
    mut takeover_gate: T,
    mut probe_anchors: P,
) -> SemanticWaitOutcome
where
    T: FnMut(u64) -> Result<(), String>,
    P: FnMut() -> Vec<UiaElementAnchor>,
{
    let t0 = Instant::now();
    let deadline = Duration::from_millis(cond.timeout_ms.max(1));
    let step = Duration::from_millis(cond.poll_interval_ms.clamp(5, 250));
    loop {
        if !ctrl.is_revision_current(cond.expected_revision)
            || !ctrl.is_generation_current(cond.expected_generation)
        {
            return SemanticWaitOutcome::Cancelled;
        }
        if takeover_gate(cond.expected_takeover_epoch).is_err() {
            return SemanticWaitOutcome::TakeoverAborted;
        }
        let anchors = probe_anchors();
        if let Some(matched_name) = evaluate_wait_predicate(&cond.predicate, &anchors) {
            return SemanticWaitOutcome::Matched {
                matched_name,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            };
        }
        if t0.elapsed() >= deadline {
            return SemanticWaitOutcome::TimedOut {
                elapsed_ms: t0.elapsed().as_millis() as u64,
            };
        }
        std::thread::sleep(step);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        capture_foreground_uia_anchors, format_uia_context, map_screen_point_to_frame,
        UiaElementAnchor, UiaTreeCache, WindowMetaKey,
    };
    use crate::win_input::FrameMapping;

    #[test]
    fn uia_coordinate_mapping_and_formatting_work() {
        let map = FrameMapping {
            frame_w: 1280,
            frame_h: 720,
            bounds_x: 0,
            bounds_y: 0,
            bounds_w: 1920,
            bounds_h: 1080,
        };
        assert_eq!(map_screen_point_to_frame(960.0, 540.0, map), Some((640, 360)));
        assert_eq!(map_screen_point_to_frame(-10.0, 540.0, map), None);

        let text = format_uia_context(&[UiaElementAnchor {
            id: 1,
            role: "Button",
            name: "发送".into(),
            cx: 640,
            cy: 360,
        }]);
        assert!(text.contains("[U1] Button \"发送\" @(640,360)"));
    }

    #[test]
    fn uia_cache_hits_on_same_meta_and_invalidates_on_window_rect_or_action() {
        let cache = UiaTreeCache::new(5000);
        let k1 = WindowMetaKey {
            hwnd: 1001,
            rect: (0, 0, 1280, 720),
            title: "Notepad".into(),
            frame_w: 1280,
            frame_h: 720,
        };
        let anchors = vec![UiaElementAnchor {
            id: 1,
            role: "Edit",
            name: "Text Editor".into(),
            cx: 400,
            cy: 300,
        }];
        cache.put(k1.clone(), anchors.clone());
        assert_eq!(cache.get(&k1).map(|v| v.len()), Some(1));

        // Window switch invalidates cache
        let k_sw = WindowMetaKey { hwnd: 2002, ..k1.clone() };
        assert!(cache.get(&k_sw).is_none());

        // Window resize/move invalidates cache (prevents stale coordinate click)
        let k_rect = WindowMetaKey { rect: (100, 50, 1380, 770), ..k1.clone() };
        assert!(cache.get(&k_rect).is_none());

        // Explicit invalidation after mutating action forces refresh
        cache.invalidate();
        assert!(cache.get(&k1).is_none());
    }

    #[test]
    fn foreground_uia_capture_completes_within_budget() {
        let map = FrameMapping {
            frame_w: 1280,
            frame_h: 720,
            bounds_x: 0,
            bounds_y: 0,
            bounds_w: 1920,
            bounds_h: 1080,
        };
        let anchors = capture_foreground_uia_anchors(map, 16, 120);
        assert!(anchors.len() <= 16);
    }

    #[test]
    fn semantic_wait_handles_match_timeout_cancel_and_takeover() {
        use super::{
            semantic_wait_with_probe, SemanticWaitOutcome, WaitCondition, WaitPredicate,
        };
        let ctrl = crate::rust_brain::TaskRevisionController::new();
        let (_tid, rev, gen) = ctrl.begin_new_task_with_generation();

        // 1. Matches on second poll
        let mut polls = 0usize;
        let cond_ok = WaitCondition {
            predicate: WaitPredicate::TextContains("保存成功".into()),
            timeout_ms: 200,
            poll_interval_ms: 5,
            expected_revision: rev,
            expected_generation: gen,
            expected_takeover_epoch: 0,
        };
        let out_ok = semantic_wait_with_probe(
            &cond_ok,
            &ctrl,
            |_| Ok(()),
            || {
                polls += 1;
                if polls >= 2 {
                    vec![UiaElementAnchor {
                        id: 1,
                        role: "Text",
                        name: "文件保存成功".into(),
                        cx: 100,
                        cy: 100,
                    }]
                } else {
                    Vec::new()
                }
            },
        );
        assert!(matches!(out_ok, SemanticWaitOutcome::Matched { .. }));

        // 2. Times out cleanly without assuming success
        let cond_to = WaitCondition {
            predicate: WaitPredicate::Exists {
                name_contains: "永不出现".into(),
            },
            timeout_ms: 25,
            poll_interval_ms: 5,
            expected_revision: rev,
            expected_generation: gen,
            expected_takeover_epoch: 0,
        };
        let out_to = semantic_wait_with_probe(&cond_to, &ctrl, |_| Ok(()), Vec::new);
        assert!(matches!(out_to, SemanticWaitOutcome::TimedOut { .. }));

        // 3. Aborts immediately on human takeover
        let out_tk = semantic_wait_with_probe(
            &cond_ok,
            &ctrl,
            |_| Err("HumanTakeoverReobserveRequired".into()),
            Vec::new,
        );
        assert_eq!(out_tk, SemanticWaitOutcome::TakeoverAborted);

        // 4. Aborts immediately when generation is superseded
        let _ = ctrl.advance_intent_generation();
        let out_cancel = semantic_wait_with_probe(&cond_ok, &ctrl, |_| Ok(()), Vec::new);
        assert_eq!(out_cancel, SemanticWaitOutcome::Cancelled);
    }

    #[test]
    fn settle_clock_filter_ignores_timestamps_and_detects_real_ui_changes() {
        use super::{has_meaningful_uia_change, is_clock_like_text};

        for clk in ["12:34", "12:34:56", "1:05 PM", "04:19 / 12:00", "00:01"] {
            assert!(is_clock_like_text(clk), "expected clock: {clk}");
        }
        for real in ["Save", "Meeting at 3:00", "213x62", "Error 404"] {
            assert!(!is_clock_like_text(real), "unexpected clock: {real}");
        }

        let base = vec![
            UiaElementAnchor { id: 1, role: "Text", name: "01:23".into(), cx: 10, cy: 10 },
            UiaElementAnchor { id: 2, role: "Button", name: "Pause".into(), cx: 50, cy: 50 },
        ];
        let mut tick = base.clone();
        tick[0].name = "01:24".into();
        assert!(!has_meaningful_uia_change("Player", &base, "Player", &tick));

        let mut real_change = base.clone();
        real_change[1].name = "Play".into();
        assert!(has_meaningful_uia_change("Player", &base, "Player", &real_change));
    }

    #[test]
    fn intersect_rect_clips_viewport_and_rejects_degenerate_overlaps() {
        use super::intersect_rect;

        assert_eq!(
            intersect_rect((0, 0, 100, 100), (40, 50, 160, 120)),
            Some((40, 50, 100, 100))
        );
        // Scrolled-out / disjoint control degenerated near (0, 0) outside window rect
        assert_eq!(intersect_rect((200, 150, 1200, 800), (0, 0, 80, 24)), None);
        assert_eq!(intersect_rect((0, 0, 1920, 1080), (0, 0, 0, 0)), None);
        // Width or height <= 2 is rejected to avoid border misclicks
        assert_eq!(intersect_rect((0, 0, 100, 100), (98, 0, 200, 100)), None);
        assert_eq!(intersect_rect((0, 0, 100, 100), (0, 99, 100, 200)), None);
        assert_eq!(
            intersect_rect((0, 0, 100, 100), (97, 0, 200, 100)),
            Some((97, 0, 100, 100))
        );
    }

    #[test]
    fn format_uia_context_with_diff_marks_only_newly_appeared_controls() {
        use super::{format_uia_context_with_diff, UiaAnchor};
        use std::collections::HashSet;

        let frame1 = vec![
            UiaAnchor {
                id: 1,
                role: "Button",
                name: "文件".into(),
                cx: 40,
                cy: 20,
            },
            UiaAnchor {
                id: 2,
                role: "Edit",
                name: "搜索".into(),
                cx: 300,
                cy: 20,
            },
        ];
        let empty = HashSet::new();
        let (txt1, sigs1) = format_uia_context_with_diff(&frame1, &empty);
        assert!(txt1.contains("@u1 Button \"文件\" @(40,20)"));
        assert!(!txt1.contains("*@u1"));
        assert_eq!(sigs1.len(), 2);

        // Frame 2: popup menu appears and shifts Edit from @u2 to @u3
        let frame2 = vec![
            UiaAnchor {
                id: 1,
                role: "Button",
                name: "文件".into(),
                cx: 40,
                cy: 20,
            },
            UiaAnchor {
                id: 2,
                role: "MenuItem",
                name: "另存为".into(),
                cx: 60,
                cy: 85,
            },
            UiaAnchor {
                id: 3,
                role: "Edit",
                name: "搜索".into(),
                cx: 300,
                cy: 20,
            },
        ];
        let (txt2, sigs2) = format_uia_context_with_diff(&frame2, &sigs1);
        assert!(txt2.contains("\n@u1 Button \"文件\" @(40,20)\n"));
        assert!(txt2.contains("\n*@u2 MenuItem \"另存为\" @(60,85)\n"));
        assert!(txt2.contains("\n@u3 Edit \"搜索\" @(300,20)\n"));
        assert_eq!(sigs2.len(), 3);
    }

    #[test]
    fn capture_and_verify_window_identity_guards_against_invalid_or_spoofed_hwnd() {
        use super::{
            capture_window_identity, verify_window_identity, GetForegroundWindow,
            UiaTraversalBudget,
        };

        #[link(name = "user32")]
        extern "system" {
            fn GetDesktopWindow() -> isize;
        }

        let default_budget = UiaTraversalBudget::default();
        assert_eq!(default_budget.max_elements, 240);

        assert_eq!(capture_window_identity(0), None);
        assert!(!verify_window_identity((0, 12345)));

        let live_hwnd = unsafe {
            let fg = GetForegroundWindow().0 as isize;
            if fg != 0 {
                fg
            } else {
                GetDesktopWindow()
            }
        };
        if live_hwnd != 0 {
            let ident = capture_window_identity(live_hwnd).expect("live HWND identity");
            assert_eq!(ident.0, live_hwnd);
            assert!(ident.1 > 0);
            assert!(verify_window_identity(ident));
            // Tampered PID / creation fingerprint must fail sandwich check
            assert!(!verify_window_identity((ident.0, ident.1 ^ (1_u64 << 32))));
        }
    }
}
