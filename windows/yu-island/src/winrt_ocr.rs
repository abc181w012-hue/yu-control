use serde::Serialize;
use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
use windows::Media::Ocr::OcrEngine;
use windows::Storage::Streams::DataWriter;
use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};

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

pub fn extract_som_markers_from_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    max_markers: usize,
) -> Vec<OcrMarker> {
    if width == 0 || height == 0 || rgba.len() < (width as usize) * (height as usize) * 4 {
        return Vec::new();
    }
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    }

    let Ok(writer) = DataWriter::new() else {
        return Vec::new();
    };
    if writer.WriteBytes(rgba).is_err() {
        return Vec::new();
    }
    let Ok(buf) = writer.DetachBuffer() else {
        return Vec::new();
    };
    let Ok(bitmap) = SoftwareBitmap::CreateCopyFromBuffer(
        &buf,
        BitmapPixelFormat::Rgba8,
        width as i32,
        height as i32,
    ) else {
        return Vec::new();
    };

    let Ok(engine) = OcrEngine::TryCreateFromUserProfileLanguages() else {
        return Vec::new();
    };
    let Ok(op) = engine.RecognizeAsync(&bitmap) else {
        return Vec::new();
    };
    let Ok(result) = op.get() else {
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
    use super::{extract_som_markers_from_rgba, format_som_context, OcrMarker};

    #[test]
    fn winrt_ocr_handles_blank_rgba_without_panicking() {
        let rgba = vec![255u8; 160 * 64 * 4];
        let markers = extract_som_markers_from_rgba(&rgba, 160, 64, 16);
        assert!(markers.is_empty());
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
}
