//! Unified action encoder for desktop GUI transitions (32-dim with 2D SinCos coordinates).

use std::f32::consts::PI;

pub const ACTION_DIM: usize = 32;

/// Canonical desktop verb slots (indices 0..12).
pub const VERB_SLOTS: [&str; 12] = [
    "click",
    "double_click",
    "right_click",
    "move",
    "drag",
    "type",
    "press",
    "hotkey",
    "scroll",
    "click_element",
    "click_text",
    "open_app",
];

/// Non-GUI bookkeeping actions excluded from world-model trajectory training.
pub fn is_non_gui_action(action: &str) -> bool {
    let first = action
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        first.as_str(),
        "" | "done" | "noop" | "say" | "look" | "wait" | "escalate" | "clear"
    )
}

/// Encode a desktop wire command into a fixed 32-dim float32 feature vector:
/// - `[0..12]`  one-hot canonical verb slot
/// - `[12]`     fallback / unknown verb slot (including `open_url` mapped with `open_app` or other)
/// - `[13..15]` normalized `(x, y)` in `[0, 1]`
/// - `[15..23]` 2D SinCos positional encoding of `(x, y)` (2 frequencies × sin/cos × 2 axes = 8 dims)
/// - `[23..25]` normalized scroll `(dx, dy)` clamped to `[-1, 1]`
/// - `[25]`     normalized text length `len / 64`
/// - `[26..29]` modifier flags (`ctrl`, `alt`, `shift`/`win`)
/// - `[29]`     click_element normalized index `id / 64`
/// - `[30..32]` drag destination delta `(x2 - x1)/w, (y2 - y1)/h`
pub fn encode_action_vec(action: &str, frame_w: f32, frame_h: f32) -> [f32; ACTION_DIM] {
    let mut vec = [0.0f32; ACTION_DIM];
    let trimmed = action.trim();
    if trimmed.is_empty() {
        vec[12] = 1.0;
        return vec;
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    let verb = parts[0].to_ascii_lowercase();
    let fw = frame_w.max(1.0);
    let fh = frame_h.max(1.0);

    let slot = if verb == "open_url" {
        Some(11)
    } else {
        VERB_SLOTS.iter().position(|&v| v == verb)
    };
    if let Some(idx) = slot {
        vec[idx] = 1.0;
    } else {
        vec[12] = 1.0;
    }

    let mut set_xy = |x_raw: f32, y_raw: f32| {
        let nx = if x_raw > 1.0 { x_raw / fw } else { x_raw }.clamp(0.0, 1.0);
        let ny = if y_raw > 1.0 { y_raw / fh } else { y_raw }.clamp(0.0, 1.0);
        vec[13] = nx;
        vec[14] = ny;
        // 2D SinCos encoding across 2 harmonic bands (1x, 4x)
        let freqs = [PI, 4.0 * PI];
        for (i, &freq) in freqs.iter().enumerate() {
            vec[15 + i * 2] = (nx * freq).sin();
            vec[16 + i * 2] = (nx * freq).cos();
            vec[19 + i * 2] = (ny * freq).sin();
            vec[20 + i * 2] = (ny * freq).cos();
        }
    };

    match verb.as_str() {
        "click" | "double_click" | "right_click" | "move" if parts.len() >= 3 => {
            if let (Ok(x), Ok(y)) = (parts[1].parse::<f32>(), parts[2].parse::<f32>()) {
                set_xy(x, y);
            }
        }
        "drag" if parts.len() >= 5 => {
            if let (Ok(x1), Ok(y1), Ok(x2), Ok(y2)) = (
                parts[1].parse::<f32>(),
                parts[2].parse::<f32>(),
                parts[3].parse::<f32>(),
                parts[4].parse::<f32>(),
            ) {
                set_xy(x1, y1);
                vec[30] = ((x2 - x1) / fw).clamp(-1.0, 1.0);
                vec[31] = ((y2 - y1) / fh).clamp(-1.0, 1.0);
            }
        }
        "scroll" if parts.len() >= 5 => {
            if let (Ok(x), Ok(y), Ok(dx), Ok(dy)) = (
                parts[1].parse::<f32>(),
                parts[2].parse::<f32>(),
                parts[3].parse::<f32>(),
                parts[4].parse::<f32>(),
            ) {
                set_xy(x, y);
                vec[23] = (dx / 500.0).clamp(-1.0, 1.0);
                vec[24] = (dy / 500.0).clamp(-1.0, 1.0);
            }
        }
        "scroll" if parts.len() >= 3 => {
            if let (Ok(dx), Ok(dy)) = (parts[1].parse::<f32>(), parts[2].parse::<f32>()) {
                vec[23] = (dx / 500.0).clamp(-1.0, 1.0);
                vec[24] = (dy / 500.0).clamp(-1.0, 1.0);
            }
        }
        "type" | "click_text" | "open_app" | "open_url" if parts.len() >= 2 => {
            let rest = trimmed
                .strip_prefix(parts[0])
                .unwrap_or("")
                .trim()
                .trim_matches('"')
                .trim_matches('\'');
            vec[25] = (rest.chars().count() as f32 / 64.0).clamp(0.0, 1.0);
        }
        "hotkey" | "press" if parts.len() >= 2 => {
            let low = parts[1..].join("+").to_ascii_lowercase();
            if low.contains("ctrl") || low.contains("control") {
                vec[26] = 1.0;
            }
            if low.contains("alt") || low.contains("option") {
                vec[27] = 1.0;
            }
            if low.contains("shift") || low.contains("win") || low.contains("meta") {
                vec[28] = 1.0;
            }
        }
        "click_element" if parts.len() >= 2 => {
            if let Ok(id) = parts[1].parse::<f32>() {
                vec[29] = (id / 64.0).clamp(0.0, 1.0);
            }
        }
        _ => {}
    }

    vec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_click_with_sincos_and_filters_non_gui() {
        let v = encode_action_vec("click 640 360", 1280.0, 720.0);
        assert_eq!(v[0], 1.0);
        assert!((v[13] - 0.5).abs() < 1e-5);
        assert!((v[14] - 0.5).abs() < 1e-5);
        assert!((v[15] - (0.5 * PI).sin()).abs() < 1e-5);
        assert!(is_non_gui_action("done \"ok\""));
        assert!(is_non_gui_action("noop"));
        assert!(!is_non_gui_action("click_element 3"));
    }

    #[test]
    fn encodes_hotkey_modifiers_and_scroll() {
        let hk = encode_action_vec("hotkey ctrl+shift+s", 1280.0, 720.0);
        assert_eq!(hk[7], 1.0);
        assert_eq!(hk[26], 1.0);
        assert_eq!(hk[28], 1.0);

        let sc = encode_action_vec("scroll 640 360 0 -250", 1280.0, 720.0);
        assert_eq!(sc[8], 1.0);
        assert!((sc[24] + 0.5).abs() < 1e-5);
    }
}
