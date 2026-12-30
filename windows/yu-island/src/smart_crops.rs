//! R1: Model-aware lossless screenshot sizing & 2x local precision crop aiming.
//! Inspired by SayHand's `crops.rs` (MIT): aligns frame dimensions to DeepSeek's 42x42 / 14-grain
//! token budget (`1722x966` max 16:9) and Claude/generic 28x28 / 1568 budget so backend vision
//! encoders never silently downscale and shift click coordinates.

#![allow(dead_code)]

const DEEPSEEK_CELL: f64 = 42.0;
const DEEPSEEK_GRAIN: f64 = 14.0;
const DEEPSEEK_MAX_TOKENS: u32 = 1024;
const GENERIC_CELL: f64 = 28.0;
const GENERIC_LIMIT: u32 = 1568;

/// Verified maximum 16:9 resolution that arrives unscaled at DeepSeek vision endpoints.
pub const DEEPSEEK_TRIED_16X9: (u32, u32) = (1722, 966);
/// Default local precision re-aim region at 100% DPI scaling (`480x270`) enlarged `2x`.
pub const PRECISION_NEAR_BASE: (f64, f64) = (480.0, 270.0);
pub const PRECISION_ZOOM: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionModelLimit {
    /// DeepSeek VLM exact 42x42 cell formula, aligned to multiples of 14.
    DeepSeekKnown,
    /// DeepSeek capped at tried 16:9 ceiling (`1722x966`).
    DeepSeekTried,
    /// Claude / unknown VLM conservative 28x28 / 1568 ceiling.
    GenericSafe,
}

/// Largest `(w, h)` that arrives at DeepSeek without server-side downscaling, up to `max_zoom`.
pub fn deepseek_lossless_size(w: u32, h: u32, max_zoom: f64) -> (u32, u32) {
    let (wf, hf) = (w.max(1) as f64, h.max(1) as f64);
    let fits = |cols: u32| {
        let by_w = (cols as f64) * DEEPSEEK_CELL / wf;
        let max_rows = (DEEPSEEK_MAX_TOKENS - 2) / (cols + 1);
        let by_h = (max_rows as f64) * DEEPSEEK_CELL / hf;
        by_w.min(by_h)
    };
    let k = (1..DEEPSEEK_MAX_TOKENS / 2)
        .map(fits)
        .fold(0.0_f64, f64::max)
        .min(max_zoom.max(0.1));
    let align = |n: f64| ((n * k / DEEPSEEK_GRAIN + 1e-6).floor().max(1.0) * DEEPSEEK_GRAIN) as u32;
    (align(wf), align(hf))
}

/// Largest `(w, h)` safe for Claude and generic vision models (`max side <= 1568`, `cells <= 1568`).
pub fn generic_lossless_size(w: u32, h: u32, max_zoom: f64) -> (u32, u32) {
    let side = |n: u32, k: f64| ((n.max(1) as f64 * k).floor() as u32).max(1);
    let fits = |k: f64| {
        let (sw, sh) = (side(w, k), side(h, k));
        sw.max(sh) <= GENERIC_LIMIT
            && (sw as f64 / GENERIC_CELL).ceil() * (sh as f64 / GENERIC_CELL).ceil()
                <= GENERIC_LIMIT as f64
    };
    let mut k = max_zoom.max(0.1);
    while !fits(k) && k > 0.05 {
        k *= 0.995;
    }
    (side(w, k), side(h, k))
}

impl VisionModelLimit {
    pub fn target_size(self, w: u32, h: u32, max_zoom: f64) -> (u32, u32) {
        match self {
            Self::DeepSeekKnown => deepseek_lossless_size(w, h, max_zoom),
            Self::DeepSeekTried => {
                let cap = DEEPSEEK_TRIED_16X9.0 as f64 / w.max(h).max(1) as f64;
                deepseek_lossless_size(w, h, max_zoom.min(cap))
            }
            Self::GenericSafe => generic_lossless_size(w, h, max_zoom),
        }
    }
}

/// Clamped local precision crop rectangle in physical screen pixels plus target sent resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrecisionCropRect {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
    pub sent_w: u32,
    pub sent_h: u32,
}

/// Compute a 2x-enlarged precision crop centered around `(target_x, target_y)` for small 4K targets.
pub fn compute_precision_crop(
    screen_w: u32,
    screen_h: u32,
    target_x: i32,
    target_y: i32,
    dpi_scale: f64,
    limit: VisionModelLimit,
) -> PrecisionCropRect {
    let sw = screen_w.max(1);
    let sh = screen_h.max(1);
    let scale = dpi_scale.clamp(1.0, 4.0);
    let crop_w = ((PRECISION_NEAR_BASE.0 * scale).round() as u32).min(sw).max(1);
    let crop_h = ((PRECISION_NEAR_BASE.1 * scale).round() as u32).min(sh).max(1);

    let cx = target_x.clamp(0, sw.saturating_sub(1) as i32) as u32;
    let cy = target_y.clamp(0, sh.saturating_sub(1) as i32) as u32;

    let half_w = crop_w / 2;
    let half_h = crop_h / 2;
    let left = cx.saturating_sub(half_w).min(sw.saturating_sub(crop_w));
    let top = cy.saturating_sub(half_h).min(sh.saturating_sub(crop_h));
    let right = (left + crop_w).min(sw);
    let bottom = (top + crop_h).min(sh);
    let (sent_w, sent_h) = limit.target_size(right - left, bottom - top, PRECISION_ZOOM);

    PrecisionCropRect {
        left,
        top,
        right,
        bottom,
        sent_w,
        sent_h,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepseek_lossless_size_aligns_to_14_and_respects_1024_token_budget() {
        let (w, h) = deepseek_lossless_size(3840, 2160, 1.0);
        assert_eq!(w % 14, 0);
        assert_eq!(h % 14, 0);
        let cols = (w as f64 / 42.0).ceil() as u32;
        let rows = (h as f64 / 42.0).ceil() as u32;
        assert!(rows * (cols + 1) + 2 <= 1024, "exceeded budget: {w}x{h}");
    }

    #[test]
    fn generic_lossless_size_stays_within_claude_1568_limits() {
        let (w, h) = generic_lossless_size(3840, 2160, 1.0);
        assert!(w.max(h) <= 1568);
        let cells = (w as f64 / 28.0).ceil() * (h as f64 / 28.0).ceil();
        assert!(cells <= 1568.0);
    }

    #[test]
    fn precision_crop_clamps_near_screen_edges_and_zooms_2x() {
        let rect = compute_precision_crop(3840, 2160, 40, 30, 1.5, VisionModelLimit::DeepSeekKnown);
        assert_eq!(rect.left, 0);
        assert_eq!(rect.top, 0);
        assert_eq!(rect.right, 720);
        assert_eq!(rect.bottom, 405);
        assert!(rect.sent_w >= 720 && rect.sent_h >= 405);
    }
}
