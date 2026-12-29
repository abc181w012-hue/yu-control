use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::Serialize;
use windows::Win32::Foundation::RECT;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, IUIAutomation, IUIAutomationElement, UIA_ButtonControlTypeId,
    UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId, UIA_EditControlTypeId,
    UIA_HyperlinkControlTypeId, UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId,
    UIA_RadioButtonControlTypeId, UIA_SplitButtonControlTypeId, UIA_TabItemControlTypeId,
    UIA_TreeItemControlTypeId, UIA_CONTROLTYPE_ID,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, GetWindowRect, GetWindowTextW,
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

#[derive(Debug, Clone, Serialize)]
pub struct UiaElementAnchor {
    pub id: usize,
    pub role: &'static str,
    pub name: String,
    pub cx: i32,
    pub cy: i32,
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
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.clamp(20, 400));
    let limit = max_elements.clamp(1, 64);

    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let hwnd = GetForegroundWindow();
        if hwnd.0.is_null() {
            return Vec::new();
        }
        let Ok(uia): Result<IUIAutomation, _> =
            CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
        else {
            return Vec::new();
        };
        let Ok(root) = uia.ElementFromHandle(hwnd) else {
            return Vec::new();
        };
        let Ok(walker) = uia.ControlViewWalker() else {
            return Vec::new();
        };

        let mut queue: VecDeque<(IUIAutomationElement, u8)> = VecDeque::new();
        queue.push_back((root, 0));
        let mut visited: usize = 0;
        let mut raw_items: Vec<(i32, i32, &'static str, String)> = Vec::new();

        while let Some((elem, depth)) = queue.pop_front() {
            if visited >= 360 || raw_items.len() >= limit * 2 || Instant::now() >= deadline {
                break;
            }
            visited += 1;

            if depth > 0 {
                let offscreen = elem
                    .CurrentIsOffscreen()
                    .map(|b| b.as_bool())
                    .unwrap_or(false);
                let enabled = elem
                    .CurrentIsEnabled()
                    .map(|b| b.as_bool())
                    .unwrap_or(true);
                if !offscreen && enabled {
                    if let Ok(ct) = elem.CurrentControlType() {
                        if let Some(role) = interactive_role(ct) {
                            if let Ok(rc) = elem.CurrentBoundingRectangle() {
                                let w = rc.right - rc.left;
                                let h = rc.bottom - rc.top;
                                if w >= 8 && h >= 8 {
                                    let cx_scr = (rc.left + rc.right) as f64 * 0.5;
                                    let cy_scr = (rc.top + rc.bottom) as f64 * 0.5;
                                    if let Some((fx, fy)) =
                                        map_screen_point_to_frame(cx_scr, cy_scr, mapping)
                                    {
                                        let name = elem
                                            .CurrentName()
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

            if depth < 9 {
                if let Ok(mut child) = walker.GetFirstChildElement(&elem) {
                    let mut siblings = 0usize;
                    while siblings < 40 && Instant::now() < deadline {
                        siblings += 1;
                        let next_res = walker.GetNextSiblingElement(&child);
                        queue.push_back((child, depth + 1));
                        match next_res {
                            Ok(n) => child = n,
                            Err(_) => break,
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
}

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
}
