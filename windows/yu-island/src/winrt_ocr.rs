use std::cell::RefCell;

use serde::Serialize;
use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
use windows::Media::Ocr::OcrEngine;
use windows::Storage::Streams::DataWriter;
use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};

thread_local! {
    static CACHED_OCR_ENGINE: RefCell<Option<OcrEngine>> = const { RefCell::new(None) };
}

fn with_reused_ocr_engine<F, R>(f: F) -> Option<R>
where
    F: FnOnce(&OcrEngine) -> Option<R>,
{
    CACHED_OCR_ENGINE.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.is_none() {
            *guard = OcrEngine::TryCreateFromUserProfileLanguages().ok();
        }
        guard.as_ref().and_then(f)
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct OcrMarker {
    pub id: usize,
    pub text: String,
    pub cx: i32,
    pub cy: i32,
    pub w: i32,
    pub h: i32,
}

pub fn extract_som_markers_from_jpeg(jpeg_bytes: &[u8], max_markers: usize) -> Vec<OcrMarker> {
    let Ok(dyn_img) = image::load_from_memory(jpeg_bytes) else {
        return Vec::new();
    };
    let rgba = dyn_img.to_rgba8();
    let (w, h) = rgba.dimensions();
    extract_som_markers_from_rgba(rgba.as_raw(), w, h, max_markers)
}

/// Zero-JPEG-decode fast path directly consuming BGRA8 pixels from DXGI/GDI screen capture.
pub fn extract_som_markers_from_bgra(
    bgra: &[u8],
    width: u32,
    height: u32,
    max_markers: usize,
) -> Vec<OcrMarker> {
    extract_som_markers_from_pixels(bgra, width, height, BitmapPixelFormat::Bgra8, max_markers)
}

pub fn extract_som_markers_from_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    max_markers: usize,
) -> Vec<OcrMarker> {
    extract_som_markers_from_pixels(rgba, width, height, BitmapPixelFormat::Rgba8, max_markers)
}

fn extract_som_markers_from_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    pixel_format: BitmapPixelFormat,
    max_markers: usize,
) -> Vec<OcrMarker> {
    let expected_len = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if width == 0 || height == 0 || pixels.len() < expected_len {
        return Vec::new();
    }
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    }

    let Ok(writer) = DataWriter::new() else {
        return Vec::new();
    };
    if writer.WriteBytes(&pixels[..expected_len]).is_err() {
        return Vec::new();
    }
    let Ok(buf) = writer.DetachBuffer() else {
        return Vec::new();
    };
    let Ok(bitmap) = SoftwareBitmap::CreateCopyFromBuffer(
        &buf,
        pixel_format,
        width as i32,
        height as i32,
    ) else {
        return Vec::new();
    };

    let Some(result) = with_reused_ocr_engine(|engine| {
        let op = engine.RecognizeAsync(&bitmap).ok()?;
        op.get().ok()
    }) else {
        return Vec::new();
    };
    let Ok(lines) = result.Lines() else {
        return Vec::new();
    };

    let mut raw_items: Vec<(i32, i32, i32, i32, String)> = Vec::new();
    for line in lines {
        let Ok(text_hstr) = line.Text() else {
            continue;
        };
        let text = text_hstr.to_string().trim().to_string();
        if text.is_empty() {
            continue;
        }
        let Ok(words) = line.Words() else {
            continue;
        };
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for word in words {
            if let Ok(rc) = word.BoundingRect() {
                if rc.Width > 0.0 && rc.Height > 0.0 {
                    min_x = min_x.min(rc.X);
                    min_y = min_y.min(rc.Y);
                    max_x = max_x.max(rc.X + rc.Width);
                    max_y = max_y.max(rc.Y + rc.Height);
                }
            }
        }
        if !min_x.is_finite() || !max_x.is_finite() {
            continue;
        }
        let bw = (max_x - min_x).round() as i32;
        let bh = (max_y - min_y).round() as i32;
        if bw < 6 || bh < 6 {
            continue;
        }
        let cx = ((min_x + max_x) * 0.5).round() as i32;
        let cy = ((min_y + max_y) * 0.5).round() as i32;
        raw_items.push((cy, cx, bw, bh, text));
    }

    raw_items.sort_by_key(|it| (it.0 / 16, it.1));

    raw_items
        .into_iter()
        .take(max_markers.clamp(1, 64))
        .enumerate()
        .map(|(idx, (cy, cx, w, h, text))| OcrMarker {
            id: idx + 1,
            text,
            cx,
            cy,
            w,
            h,
        })
        .collect()
}

fn normalize_ocr_query(s: &str) -> String {
    s.chars()
        .filter(|c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '"' | '\'' | '“' | '”' | ':' | '：' | '·' | ',' | '，' | '.' | '。'
                )
        })
        .flat_map(char::to_lowercase)
        .collect()
}

/// Find the best matching OCR marker for a target text query (e.g. `click_text "撤回"`).
/// Priority: exact normalized match > shortest containing text > reverse contains, tie-broken by distance to `hint_xy`.
pub fn find_marker_by_text<'a>(
    markers: &'a [OcrMarker],
    query: &str,
    hint_xy: Option<(f64, f64)>,
) -> Option<&'a OcrMarker> {
    let q = normalize_ocr_query(query);
    if q.is_empty() {
        return None;
    }
    let q_chars = q.chars().count();

    let mut best: Option<(u8, usize, f64, &'a OcrMarker)> = None;
    for m in markers {
        let t = normalize_ocr_query(&m.text);
        if t.is_empty() {
            continue;
        }
        let t_chars = t.chars().count();
        let tier = if t == q {
            0u8
        } else if t.contains(&q) {
            1u8
        } else if q_chars >= 2 && t_chars >= 2 && q.contains(&t) {
            2u8
        } else {
            continue;
        };
        let extra_len = t_chars.abs_diff(q_chars);
        let dist2 = match hint_xy {
            Some((hx, hy)) => {
                let dx = m.cx as f64 - hx;
                let dy = m.cy as f64 - hy;
                dx * dx + dy * dy
            }
            None => 0.0,
        };
        match best {
            None => best = Some((tier, extra_len, dist2, m)),
            Some((bt, bl, bd, _)) if (tier, extra_len, dist2) < (bt, bl, bd) => {
                best = Some((tier, extra_len, dist2, m));
            }
            _ => {}
        }
    }
    best.map(|(_, _, _, m)| m)
}

/// Snap a near-miss pointer coordinate `(fx, fy)` onto the nearest compact OCR label center.
/// Only snaps compact buttons/menu items (`w <= 120, h <= 44`) whose center is within `max_dist_px`,
/// and never yanks a click that already lands inside the label bounding box.
pub fn snap_point_to_marker<'a>(
    markers: &'a [OcrMarker],
    fx: f64,
    fy: f64,
    max_dist_px: f64,
) -> Option<&'a OcrMarker> {
    let max_d = max_dist_px.max(1.0);
    let max_d2 = max_d * max_d;
    let mut best: Option<(f64, f64, &'a OcrMarker)> = None;
    for m in markers {
        // Only snap compact menu items / short buttons, never wide ribbons or sentences
        if m.w > 120 || m.h > 44 {
            continue;
        }
        let half_w = (m.w.max(4) as f64) * 0.5;
        let half_h = (m.h.max(4) as f64) * 0.5;
        let dx_edge = ((fx - m.cx as f64).abs() - half_w).max(0.0);
        let dy_edge = ((fy - m.cy as f64).abs() - half_h).max(0.0);
        // Already inside the target text box: no need to shift
        if dx_edge == 0.0 && dy_edge == 0.0 {
            return None;
        }
        let dx_c = fx - m.cx as f64;
        let dy_c = fy - m.cy as f64;
        let center_d2 = dx_c * dx_c + dy_c * dy_c;
        if center_d2 > max_d2 {
            continue;
        }
        let edge_d2 = dx_edge * dx_edge + dy_edge * dy_edge;
        match best {
            None => best = Some((edge_d2, center_d2, m)),
            Some((be, bc, _)) if (edge_d2, center_d2) < (be, bc) => {
                best = Some((edge_d2, center_d2, m));
            }
            _ => {}
        }
    }
    best.map(|(_, _, m)| m)
}

pub fn format_som_context(markers: &[OcrMarker]) -> String {
    if markers.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "Windows WinRT OCR Set-of-Mark anchors (centers mapped to this screenshot; click @(X,Y) for self-drawn/Electron/Canvas UI when UIA is missing):\n",
    );
    for m in markers {
        let clean = m.text.replace('\n', " ").replace('"', "'");
        let clipped: String = clean.chars().take(40).collect();
        out.push_str(&format!("[O{}] \"{}\" @({},{})\n", m.id, clipped, m.cx, m.cy));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        extract_som_markers_from_rgba, find_marker_by_text, format_som_context,
        snap_point_to_marker, OcrMarker,
    };

    #[test]
    fn winrt_ocr_handles_blank_rgba_and_bgra_with_engine_reuse() {
        let blank = vec![255u8; 160 * 64 * 4];
        assert!(extract_som_markers_from_rgba(&blank, 160, 64, 16).is_empty());
        assert!(super::extract_som_markers_from_bgra(&blank, 160, 64, 16).is_empty());
        // Second call exercises thread-local cached OcrEngine reuse path
        assert!(super::extract_som_markers_from_bgra(&blank, 160, 64, 16).is_empty());
    }

    #[test]
    fn som_context_formats_anchors_cleanly() {
        let sample = vec![
            OcrMarker {
                id: 1,
                text: "发送".into(),
                cx: 1200,
                cy: 700,
                w: 44,
                h: 22,
            },
            OcrMarker {
                id: 2,
                text: "Search".into(),
                cx: 320,
                cy: 90,
                w: 60,
                h: 20,
            },
        ];
        let text = format_som_context(&sample);
        assert!(text.contains("[O1] \"发送\" @(1200,700)"));
        assert!(text.contains("[O2] \"Search\" @(320,90)"));
    }

    #[test]
    fn find_marker_prefers_exact_and_shortest_match() {
        let markers = vec![
            OcrMarker {
                id: 1,
                text: "我把这条消息撤回了".into(),
                cx: 300,
                cy: 200,
                w: 180,
                h: 24,
            },
            OcrMarker {
                id: 2,
                text: "撤回".into(),
                cx: 512,
                cy: 268,
                w: 42,
                h: 20,
            },
        ];
        let hit = find_marker_by_text(&markers, "撤回", None).expect("should match");
        assert_eq!(hit.id, 2);
        assert_eq!((hit.cx, hit.cy), (512, 268));
    }

    #[test]
    fn snap_point_locks_to_nearest_compact_marker() {
        let markers = vec![
            OcrMarker {
                id: 1,
                text: "转发".into(),
                cx: 510,
                cy: 230,
                w: 42,
                h: 20,
            },
            OcrMarker {
                id: 2,
                text: "撤回".into(),
                cx: 512,
                cy: 268,
                w: 42,
                h: 20,
            },
            OcrMarker {
                id: 3,
                text: "这是一段非常长非常长的正文说明不应当被当成按钮吸附".into(),
                cx: 512,
                cy: 265,
                w: 360,
                h: 24,
            },
        ];
        // Near-miss just outside the "撤回" box (cx=512, w=42 -> left edge 491, cy=268, h=20 -> top 258)
        let snapped = snap_point_to_marker(&markers, 489.0, 264.0, 26.0).expect("should snap near-miss");
        assert_eq!(snapped.text, "撤回");
        // Already inside box -> no pull
        assert!(snap_point_to_marker(&markers, 510.0, 268.0, 26.0).is_none());
        // Far away -> no snap
        assert!(snap_point_to_marker(&markers, 100.0, 100.0, 26.0).is_none());
    }
}
