use std::f64::consts::PI;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use image::{codecs::jpeg::JpegEncoder, ColorType, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::win_input::execute_stroke_polyline;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CadLayer {
    pub name: String,
    #[serde(default = "default_aci_color")]
    pub color: i32,
}

fn default_aci_color() -> i32 {
    7
}

fn default_layer() -> String {
    "0".to_string()
}

fn default_text_height() -> f64 {
    6.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CadEntity {
    Line {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    Circle {
        cx: f64,
        cy: f64,
        r: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    Arc {
        cx: f64,
        cy: f64,
        r: f64,
        start_deg: f64,
        end_deg: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    Polyline {
        points: Vec<[f64; 2]>,
        #[serde(default)]
        closed: bool,
        #[serde(default = "default_layer")]
        layer: String,
    },
    Text {
        x: f64,
        y: f64,
        text: String,
        #[serde(default = "default_text_height")]
        height: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    /// Parametric 4-corner mounting holes computed deterministically in Rust (eliminates LLM coordinate arithmetic bugs).
    CornerHoles {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        inset_x: f64,
        inset_y: f64,
        r: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    /// Parametric bolt-hole circle array around (cx, cy) with pitch-circle diameter `pcd`.
    BoltCircle {
        cx: f64,
        cy: f64,
        pcd: f64,
        count: usize,
        hole_r: f64,
        #[serde(default)]
        start_deg: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    /// Orthogonal center crosshairs centered at (cx, cy).
    CenterCross {
        cx: f64,
        cy: f64,
        len_x: f64,
        len_y: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    /// Engineering linear dimension line with extension lines, 15-deg arrowheads, and text label.
    Dimension {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        offset: f64,
        label: String,
        #[serde(default = "default_layer")]
        layer: String,
    },
    /// Mechanical rounded rectangle with exact fillet radius arcs.
    RoundedRect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        fillet_r: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    /// 45-degree engineering section hatch lines clipped inside a rectangle.
    HatchRect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        #[serde(default = "default_hatch_spacing")]
        spacing: f64,
        #[serde(default = "default_layer")]
        layer: String,
    },
    /// Standard engineering sheet border + bottom-right title block.
    TitleBlock {
        drawing_no: String,
        title: String,
        #[serde(default = "default_scale")]
        scale: String,
        #[serde(default = "default_material")]
        material: String,
    },
}

fn default_hatch_spacing() -> f64 {
    6.0
}

fn default_scale() -> String {
    "1:1".to_string()
}

fn default_material() -> String {
    "AL6061-T6".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CadBlueprint {
    #[serde(default = "default_title")]
    pub title: String,
    #[serde(default = "default_units")]
    pub units: String,
    #[serde(default)]
    pub layers: Vec<CadLayer>,
    pub entities: Vec<CadEntity>,
}

fn default_title() -> String {
    "yu_cad_drawing".to_string()
}

fn default_units() -> String {
    "mm".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct CadExportReport {
    pub dxf_path: String,
    pub preview_jpg_path: String,
    pub entity_count: usize,
    pub layer_count: usize,
    pub bbox_min: [f64; 2],
    pub bbox_max: [f64; 2],
    pub warnings: Vec<String>,
}

fn timestamp_slug() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn default_cad_output_dir() -> PathBuf {
    let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".yu-control").join("cad")
}

pub fn default_drawings_output_dir() -> PathBuf {
    let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".yu-control").join("drawings")
}

fn update_bbox(min_xy: &mut [f64; 2], max_xy: &mut [f64; 2], x: f64, y: f64) {
    if x < min_xy[0] {
        min_xy[0] = x;
    }
    if y < min_xy[1] {
        min_xy[1] = y;
    }
    if x > max_xy[0] {
        max_xy[0] = x;
    }
    if y > max_xy[1] {
        max_xy[1] = y;
    }
}

/// Expand high-level parametric engineering primitives into exact base DXF entities.
fn expand_parametric_entities(entities: &[CadEntity]) -> (Vec<CadEntity>, Vec<String>) {
    let mut out = Vec::with_capacity(entities.len() * 2);
    let mut warnings = Vec::new();
    for ent in entities {
        match ent {
            CadEntity::CornerHoles {
                x,
                y,
                w,
                h,
                inset_x,
                inset_y,
                r,
                layer,
            } => {
                if *r <= 0.0 || *w <= 2.0 * inset_x || *h <= 2.0 * inset_y {
                    warnings.push("CornerHoles inset exceeds plate dimensions".into());
                    continue;
                }
                let coords = [
                    (x + inset_x, y + inset_y),
                    (x + w - inset_x, y + inset_y),
                    (x + inset_x, y + h - inset_y),
                    (x + w - inset_x, y + h - inset_y),
                ];
                for (cx, cy) in coords {
                    out.push(CadEntity::Circle {
                        cx,
                        cy,
                        r: *r,
                        layer: layer.clone(),
                    });
                    let tick = (*r * 1.45).max(3.0);
                    out.push(CadEntity::Line {
                        x1: cx - tick,
                        y1: cy,
                        x2: cx + tick,
                        y2: cy,
                        layer: "CENTER".into(),
                    });
                    out.push(CadEntity::Line {
                        x1: cx,
                        y1: cy - tick,
                        x2: cx,
                        y2: cy + tick,
                        layer: "CENTER".into(),
                    });
                }
            }
            CadEntity::BoltCircle {
                cx,
                cy,
                pcd,
                count,
                hole_r,
                start_deg,
                layer,
            } => {
                let n = (*count).clamp(1, 64);
                let rad = (*pcd * 0.5).max(1.0);
                // Pitch circle reference
                out.push(CadEntity::Circle {
                    cx: *cx,
                    cy: *cy,
                    r: rad,
                    layer: "CENTER".into(),
                });
                for i in 0..n {
                    let ang = (*start_deg + (360.0 * i as f64) / n as f64).to_radians();
                    let hx = cx + rad * ang.cos();
                    let hy = cy + rad * ang.sin();
                    out.push(CadEntity::Circle {
                        cx: hx,
                        cy: hy,
                        r: hole_r.abs().max(0.5),
                        layer: layer.clone(),
                    });
                }
            }
            CadEntity::CenterCross {
                cx,
                cy,
                len_x,
                len_y,
                layer,
            } => {
                out.push(CadEntity::Line {
                    x1: cx - len_x * 0.5,
                    y1: *cy,
                    x2: cx + len_x * 0.5,
                    y2: *cy,
                    layer: layer.clone(),
                });
                out.push(CadEntity::Line {
                    x1: *cx,
                    y1: cy - len_y * 0.5,
                    x2: *cx,
                    y2: cy + len_y * 0.5,
                    layer: layer.clone(),
                });
            }
            CadEntity::Dimension {
                x1,
                y1,
                x2,
                y2,
                offset,
                label,
                layer,
            } => {
                let dx = x2 - x1;
                let dy = y2 - y1;
                let dist = (dx * dx + dy * dy).sqrt().max(1e-6);
                let nx = -dy / dist;
                let ny = dx / dist;
                let ox = nx * offset;
                let oy = ny * offset;
                let p1 = (x1 + ox, y1 + oy);
                let p2 = (x2 + ox, y2 + oy);
                // Extension lines + dimension line + text
                out.push(CadEntity::Line {
                    x1: *x1,
                    y1: *y1,
                    x2: p1.0,
                    y2: p1.1,
                    layer: layer.clone(),
                });
                out.push(CadEntity::Line {
                    x1: *x2,
                    y1: *y2,
                    x2: p2.0,
                    y2: p2.1,
                    layer: layer.clone(),
                });
                out.push(CadEntity::Line {
                    x1: p1.0,
                    y1: p1.1,
                    x2: p2.0,
                    y2: p2.1,
                    layer: layer.clone(),
                });
                // 15-degree arrowheads at both ends of dimension line
                let ux = dx / dist;
                let uy = dy / dist;
                let arrow_len = (dist * 0.045).clamp(2.5, 6.0);
                let arrow_w = arrow_len * 0.32;
                for (tip, dir_sign) in [(p1, 1.0f64), (p2, -1.0f64)] {
                    let bx = tip.0 + ux * arrow_len * dir_sign;
                    let by = tip.1 + uy * arrow_len * dir_sign;
                    out.push(CadEntity::Line {
                        x1: tip.0,
                        y1: tip.1,
                        x2: bx + nx * arrow_w,
                        y2: by + ny * arrow_w,
                        layer: layer.clone(),
                    });
                    out.push(CadEntity::Line {
                        x1: tip.0,
                        y1: tip.1,
                        x2: bx - nx * arrow_w,
                        y2: by - ny * arrow_w,
                        layer: layer.clone(),
                    });
                }
                out.push(CadEntity::Text {
                    x: (p1.0 + p2.0) * 0.5 - (label.len() as f64 * 1.6),
                    y: (p1.1 + p2.1) * 0.5 + if *offset >= 0.0 { 3.2 } else { -7.2 },
                    text: label.clone(),
                    height: 5.5,
                    layer: layer.clone(),
                });
            }
            CadEntity::RoundedRect {
                x,
                y,
                w,
                h,
                fillet_r,
                layer,
            } => {
                let r = fillet_r.abs().min(w * 0.45).min(h * 0.45);
                if r < 0.2 {
                    out.push(CadEntity::Rect {
                        x: *x,
                        y: *y,
                        w: *w,
                        h: *h,
                        layer: layer.clone(),
                    });
                } else {
                    // 4 straight edges + 4 corner arcs
                    out.push(CadEntity::Line { x1: x + r, y1: *y, x2: x + w - r, y2: *y, layer: layer.clone() });
                    out.push(CadEntity::Line { x1: x + w, y1: y + r, x2: x + w, y2: y + h - r, layer: layer.clone() });
                    out.push(CadEntity::Line { x1: x + w - r, y1: y + h, x2: x + r, y2: y + h, layer: layer.clone() });
                    out.push(CadEntity::Line { x1: *x, y1: y + h - r, x2: *x, y2: y + r, layer: layer.clone() });
                    out.push(CadEntity::Arc { cx: x + w - r, cy: y + r, r, start_deg: 270.0, end_deg: 360.0, layer: layer.clone() });
                    out.push(CadEntity::Arc { cx: x + w - r, cy: y + h - r, r, start_deg: 0.0, end_deg: 90.0, layer: layer.clone() });
                    out.push(CadEntity::Arc { cx: x + r, cy: y + h - r, r, start_deg: 90.0, end_deg: 180.0, layer: layer.clone() });
                    out.push(CadEntity::Arc { cx: x + r, cy: y + r, r, start_deg: 180.0, end_deg: 270.0, layer: layer.clone() });
                }
            }
            CadEntity::HatchRect {
                x,
                y,
                w,
                h,
                spacing,
                layer,
            } => {
                let step = spacing.abs().max(2.0);
                let mut d = step;
                while d < w + h {
                    let x1 = if d <= *h { *x } else { x + (d - h) };
                    let y1 = if d <= *h { y + d } else { y + h };
                    let x2 = if d <= *w { x + d } else { x + w };
                    let y2 = if d <= *w { *y } else { y + (d - w) };
                    out.push(CadEntity::Line {
                        x1,
                        y1,
                        x2,
                        y2,
                        layer: layer.clone(),
                    });
                    d += step;
                }
            }
            CadEntity::TitleBlock {
                drawing_no,
                title,
                scale,
                material,
            } => {
                // Deferred until bbox is computed below; keep marker
                out.push(CadEntity::TitleBlock {
                    drawing_no: drawing_no.clone(),
                    title: title.clone(),
                    scale: scale.clone(),
                    material: material.clone(),
                });
            }
            other => out.push(other.clone()),
        }
    }
    (out, warnings)
}

/// Minimal 5x7 uppercase/digit bitmap font for crisp engineering annotations on CAD blueprint previews.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        _ => [0b00000; 7],
    }
}

fn draw_text_rgb(img: &mut RgbImage, x0: i32, y0: i32, text: &str, scale: i32, col: Rgb<u8>) {
    let s = scale.clamp(1, 4);
    let (w, h) = (img.width() as i32, img.height() as i32);
    for (ci, ch) in text.chars().enumerate() {
        let g = glyph_5x7(ch);
        let bx = x0 + (ci as i32) * (6 * s);
        for (row, &bits) in g.iter().enumerate() {
            for col_i in 0..5 {
                if (bits & (1 << (4 - col_i))) != 0 {
                    for sy in 0..s {
                        for sx in 0..s {
                            let px = bx + col_i * s + sx;
                            let py = y0 + (row as i32) * s + sy;
                            if px >= 0 && px < w && py >= 0 && py < h {
                                img.put_pixel(px as u32, py as u32, col);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_styled_line_rgb(
    img: &mut RgbImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: Rgb<u8>,
    thickness: i32,
    dashed: bool,
) {
    if !dashed {
        draw_line_rgb(img, x0, y0, x1, y1, col, thickness);
        return;
    }
    let (w, h) = (img.width() as i32, img.height() as i32);
    let dx = (x1 - x0).abs();
    let dy = (y1 - y0).abs();
    let steps = dx.max(dy).max(1);
    let r = (thickness - 1).max(0);
    for i in 0..=steps {
        // Centerline dash-dot pattern: 14px on, 5px gap, 3px dot, 5px gap
        let phase = i % 27;
        if (14..19).contains(&phase) || phase >= 22 {
            continue;
        }
        let t = i as f64 / steps as f64;
        let px = (x0 as f64 + (x1 - x0) as f64 * t).round() as i32;
        let py = (y0 as f64 + (y1 - y0) as f64 * t).round() as i32;
        for oy in -r..=r {
            for ox in -r..=r {
                let nx = px + ox;
                let ny = py + oy;
                if nx >= 0 && nx < w && ny >= 0 && ny < h {
                    img.put_pixel(nx as u32, ny as u32, col);
                }
            }
        }
    }
}

/// Draw a 1024x768 dark-blueprint engineering preview raster JPEG with centerlines, hatch, and vector annotations.
fn render_cad_preview_jpg(
    entities: &[CadEntity],
    min_xy: [f64; 2],
    max_xy: [f64; 2],
) -> Result<Vec<u8>, String> {
    let w = 1024u32;
    let h = 768u32;
    let mut img = RgbImage::from_pixel(w, h, Rgb([12, 18, 29]));
    // Subtle engineering grid
    for gx in (0..w).step_by(32) {
        for gy in 0..h {
            img.put_pixel(gx, gy, Rgb([18, 27, 42]));
        }
    }
    for gy in (0..h).step_by(32) {
        for gx in 0..w {
            img.put_pixel(gx, gy, Rgb([18, 27, 42]));
        }
    }

    let span_x = (max_xy[0] - min_xy[0]).max(1.0);
    let span_y = (max_xy[1] - min_xy[1]).max(1.0);
    let margin = 56.0;
    let scale = ((w as f64 - margin * 2.0) / span_x).min((h as f64 - margin * 2.0) / span_y);
    let off_x = (w as f64 - span_x * scale) * 0.5 - min_xy[0] * scale;
    let off_y = (h as f64 - span_y * scale) * 0.5 + max_xy[1] * scale;

    let to_px = |x: f64, y: f64| -> (i32, i32) {
        (
            (off_x + x * scale).round() as i32,
            (off_y - y * scale).round() as i32,
        )
    };

    let layer_rgb = |layer: &str| -> Rgb<u8> {
        match layer.to_ascii_uppercase().as_str() {
            "CENTER" => Rgb([239, 68, 68]),
            "DIM" => Rgb([250, 204, 21]),
            "HOLES" => Rgb([52, 211, 153]),
            "HATCH" => Rgb([96, 165, 250]),
            "FRAME" => Rgb([148, 163, 184]),
            _ => Rgb([241, 245, 249]),
        }
    };

    for ent in entities {
        match ent {
            CadEntity::Line {
                x1,
                y1,
                x2,
                y2,
                layer,
            } => {
                let p0 = to_px(*x1, *y1);
                let p1 = to_px(*x2, *y2);
                let dashed = layer.eq_ignore_ascii_case("CENTER") || layer.eq_ignore_ascii_case("HIDDEN");
                let thick = if layer.eq_ignore_ascii_case("OUTLINE") { 2 } else { 1 };
                draw_styled_line_rgb(&mut img, p0.0, p0.1, p1.0, p1.1, layer_rgb(layer), thick, dashed);
            }
            CadEntity::Rect {
                x,
                y,
                w: rw,
                h: rh,
                layer,
            } => {
                let pts = [
                    to_px(*x, *y),
                    to_px(x + rw, *y),
                    to_px(x + rw, y + rh),
                    to_px(*x, y + rh),
                ];
                let col = layer_rgb(layer);
                let thick = if layer.eq_ignore_ascii_case("OUTLINE") { 2 } else { 1 };
                for i in 0..4 {
                    let a = pts[i];
                    let b = pts[(i + 1) % 4];
                    draw_line_rgb(&mut img, a.0, a.1, b.0, b.1, col, thick);
                }
            }
            CadEntity::Circle { cx, cy, r, layer } => {
                let col = layer_rgb(layer);
                let dashed = layer.eq_ignore_ascii_case("CENTER");
                let segs = 64;
                for i in 0..segs {
                    if dashed && i % 2 == 1 {
                        continue;
                    }
                    let a0 = 2.0 * PI * (i as f64) / (segs as f64);
                    let a1 = 2.0 * PI * ((i + 1) as f64) / (segs as f64);
                    let p0 = to_px(cx + r * a0.cos(), cy + r * a0.sin());
                    let p1 = to_px(cx + r * a1.cos(), cy + r * a1.sin());
                    draw_line_rgb(&mut img, p0.0, p0.1, p1.0, p1.1, col, 1);
                }
            }
            CadEntity::Arc {
                cx,
                cy,
                r,
                start_deg,
                end_deg,
                layer,
            } => {
                let col = layer_rgb(layer);
                let mut sweep = end_deg - start_deg;
                if sweep <= 0.0 {
                    sweep += 360.0;
                }
                let segs = 32;
                let thick = if layer.eq_ignore_ascii_case("OUTLINE") { 2 } else { 1 };
                for i in 0..segs {
                    let a0 = (start_deg + sweep * (i as f64) / (segs as f64)).to_radians();
                    let a1 = (start_deg + sweep * ((i + 1) as f64) / (segs as f64)).to_radians();
                    let p0 = to_px(cx + r * a0.cos(), cy + r * a0.sin());
                    let p1 = to_px(cx + r * a1.cos(), cy + r * a1.sin());
                    draw_line_rgb(&mut img, p0.0, p0.1, p1.0, p1.1, col, thick);
                }
            }
            CadEntity::Polyline {
                points,
                closed,
                layer,
            } => {
                let col = layer_rgb(layer);
                for win in points.windows(2) {
                    let p0 = to_px(win[0][0], win[0][1]);
                    let p1 = to_px(win[1][0], win[1][1]);
                    draw_line_rgb(&mut img, p0.0, p0.1, p1.0, p1.1, col, 2);
                }
                if *closed && points.len() >= 3 {
                    let p0 = to_px(points[points.len() - 1][0], points[points.len() - 1][1]);
                    let p1 = to_px(points[0][0], points[0][1]);
                    draw_line_rgb(&mut img, p0.0, p0.1, p1.0, p1.1, col, 2);
                }
            }
            CadEntity::Text { x, y, text, layer, .. } => {
                let p = to_px(*x, *y);
                draw_text_rgb(&mut img, p.0, p.1 - 12, text, 2, layer_rgb(layer));
            }
            _ => {}
        }
    }

    let mut out = Vec::new();
    let mut cur = Cursor::new(&mut out);
    JpegEncoder::new_with_quality(&mut cur, 92)
        .encode(img.as_raw(), w, h, ColorType::Rgb8.into())
        .map_err(|e| format!("encode cad preview failed: {e}"))?;
    Ok(out)
}

/// Generate a standard AC1009 (R12) DXF file + engineering blueprint preview JPEG.
pub fn write_blueprint_to_dxf(
    blueprint: &CadBlueprint,
    out_path: Option<&Path>,
) -> Result<CadExportReport, String> {
    if blueprint.entities.is_empty() {
        return Err("CAD blueprint contains zero entities".into());
    }
    let (mut expanded, warnings) = expand_parametric_entities(&blueprint.entities);
    if expanded.is_empty() {
        return Err("CAD blueprint produced zero valid entities after validation".into());
    }

    // Expand deferred TitleBlock around the computed geometric bounding box
    let mut tb_spec: Option<(String, String, String, String)> = None;
    expanded.retain(|e| {
        if let CadEntity::TitleBlock {
            drawing_no,
            title,
            scale,
            material,
        } = e
        {
            tb_spec = Some((
                drawing_no.clone(),
                title.clone(),
                scale.clone(),
                material.clone(),
            ));
            false
        } else {
            true
        }
    });
    if let Some((drawing_no, title, scale, material)) = tb_spec {
        let mut g_min = [f64::INFINITY, f64::INFINITY];
        let mut g_max = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        for ent in &expanded {
            match ent {
                CadEntity::Line { x1, y1, x2, y2, .. } => {
                    update_bbox(&mut g_min, &mut g_max, *x1, *y1);
                    update_bbox(&mut g_min, &mut g_max, *x2, *y2);
                }
                CadEntity::Rect { x, y, w, h, .. } => {
                    update_bbox(&mut g_min, &mut g_max, *x, *y);
                    update_bbox(&mut g_min, &mut g_max, x + w, y + h);
                }
                CadEntity::Circle { cx, cy, r, .. } | CadEntity::Arc { cx, cy, r, .. } => {
                    update_bbox(&mut g_min, &mut g_max, cx - r, cy - r);
                    update_bbox(&mut g_min, &mut g_max, cx + r, cy + r);
                }
                _ => {}
            }
        }
        if g_min[0].is_finite() {
            let pad_x = ((g_max[0] - g_min[0]) * 0.22).max(24.0);
            let pad_y = ((g_max[1] - g_min[1]) * 0.28).max(28.0);
            let fx = g_min[0] - pad_x;
            let fy = g_min[1] - pad_y * 1.35;
            let fw = (g_max[0] - g_min[0]) + pad_x * 2.0;
            let fh = (g_max[1] - g_min[1]) + pad_y * 2.35;
            expanded.push(CadEntity::Rect { x: fx, y: fy, w: fw, h: fh, layer: "FRAME".into() });
            expanded.push(CadEntity::Rect { x: fx + 3.0, y: fy + 3.0, w: fw - 6.0, h: fh - 6.0, layer: "FRAME".into() });
            let tb_w = (fw * 0.44).clamp(65.0, 120.0);
            let tb_h = (fh * 0.16).clamp(18.0, 28.0);
            let tbx = fx + fw - 3.0 - tb_w;
            let tby = fy + 3.0;
            expanded.push(CadEntity::Rect { x: tbx, y: tby, w: tb_w, h: tb_h, layer: "FRAME".into() });
            expanded.push(CadEntity::Line { x1: tbx, y1: tby + tb_h * 0.5, x2: tbx + tb_w, y2: tby + tb_h * 0.5, layer: "FRAME".into() });
            expanded.push(CadEntity::Text { x: tbx + 3.0, y: tby + tb_h * 0.62, text: format!("DWG:{drawing_no} {title}"), height: 4.5, layer: "DIM".into() });
            expanded.push(CadEntity::Text { x: tbx + 3.0, y: tby + tb_h * 0.15, text: format!("SCALE:{scale} MAT:{material}"), height: 4.0, layer: "FRAME".into() });
        }
    }

    let target = match out_path {
        Some(p) => p.to_path_buf(),
        None => {
            let dir = default_cad_output_dir();
            fs::create_dir_all(&dir).map_err(|e| format!("create cad dir failed: {e}"))?;
            let safe_title: String = blueprint
                .title
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .take(32)
                .collect();
            let stem = if safe_title.trim_matches('_').is_empty() {
                "drawing".to_string()
            } else {
                safe_title
            };
            dir.join(format!("{stem}_{}.dxf", timestamp_slug()))
        }
    };
    if let Some(parent) = target.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let mut min_xy = [f64::INFINITY, f64::INFINITY];
    let mut max_xy = [f64::NEG_INFINITY, f64::NEG_INFINITY];

    let mut dxf = String::with_capacity(6144);
    dxf.push_str(
        "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n",
    );

    dxf.push_str(
        "0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLTYPE\n70\n3\n\
         0\nLTYPE\n2\nCONTINUOUS\n70\n0\n3\nSolid line\n72\n65\n73\n0\n40\n0.0\n\
         0\nLTYPE\n2\nCENTER\n70\n0\n3\nCenter ____ _ ____\n72\n65\n73\n4\n40\n2.0\n49\n1.25\n49\n-0.25\n49\n0.25\n49\n-0.25\n\
         0\nLTYPE\n2\nDASHED\n70\n0\n3\nDashed __ __ __\n72\n65\n73\n2\n40\n0.75\n49\n0.5\n49\n-0.25\n\
         0\nENDTAB\n0\nTABLE\n2\nLAYER\n",
    );
    let mut layers = blueprint.layers.clone();
    for (req_name, req_col) in [
        ("0", 7),
        ("OUTLINE", 7),
        ("CENTER", 1),
        ("DIM", 2),
        ("HOLES", 3),
        ("HATCH", 4),
        ("FRAME", 8),
    ] {
        if !layers.iter().any(|l| l.name.eq_ignore_ascii_case(req_name)) {
            layers.push(CadLayer {
                name: req_name.into(),
                color: req_col,
            });
        }
    }
    dxf.push_str(&format!("70\n{}\n", layers.len()));
    for layer in &layers {
        let ltype = if layer.name.eq_ignore_ascii_case("CENTER") {
            "CENTER"
        } else if layer.name.eq_ignore_ascii_case("HIDDEN") {
            "DASHED"
        } else {
            "CONTINUOUS"
        };
        dxf.push_str(&format!(
            "0\nLAYER\n2\n{}\n70\n0\n62\n{}\n6\n{ltype}\n",
            layer.name,
            layer.color.clamp(1, 255)
        ));
    }
    dxf.push_str("0\nENDTAB\n0\nENDSEC\n");

    dxf.push_str("0\nSECTION\n2\nENTITIES\n");
    let mut emitted = 0usize;
    for ent in &expanded {
        match ent {
            CadEntity::Line {
                x1,
                y1,
                x2,
                y2,
                layer,
            } => {
                update_bbox(&mut min_xy, &mut max_xy, *x1, *y1);
                update_bbox(&mut min_xy, &mut max_xy, *x2, *y2);
                dxf.push_str(&format!(
                    "0\nLINE\n8\n{layer}\n10\n{x1:.4}\n20\n{y1:.4}\n30\n0.0\n11\n{x2:.4}\n21\n{y2:.4}\n31\n0.0\n"
                ));
                emitted += 1;
            }
            CadEntity::Rect {
                x,
                y,
                w,
                h,
                layer,
            } => {
                let pts = [(*x, *y), (x + w, *y), (x + w, y + h), (*x, y + h)];
                for &(px, py) in &pts {
                    update_bbox(&mut min_xy, &mut max_xy, px, py);
                }
                dxf.push_str(&format!("0\nPOLYLINE\n8\n{layer}\n66\n1\n70\n1\n"));
                for &(px, py) in &pts {
                    dxf.push_str(&format!(
                        "0\nVERTEX\n8\n{layer}\n10\n{px:.4}\n20\n{py:.4}\n30\n0.0\n"
                    ));
                }
                dxf.push_str(&format!("0\nSEQEND\n8\n{layer}\n"));
                emitted += 1;
            }
            CadEntity::Circle { cx, cy, r, layer } => {
                let rad = r.abs().max(0.01);
                update_bbox(&mut min_xy, &mut max_xy, cx - rad, cy - rad);
                update_bbox(&mut min_xy, &mut max_xy, cx + rad, cy + rad);
                dxf.push_str(&format!(
                    "0\nCIRCLE\n8\n{layer}\n10\n{cx:.4}\n20\n{cy:.4}\n30\n0.0\n40\n{rad:.4}\n"
                ));
                emitted += 1;
            }
            CadEntity::Arc {
                cx,
                cy,
                r,
                start_deg,
                end_deg,
                layer,
            } => {
                let rad = r.abs().max(0.01);
                update_bbox(&mut min_xy, &mut max_xy, cx - rad, cy - rad);
                update_bbox(&mut min_xy, &mut max_xy, cx + rad, cy + rad);
                dxf.push_str(&format!(
                    "0\nARC\n8\n{layer}\n10\n{cx:.4}\n20\n{cy:.4}\n30\n0.0\n40\n{rad:.4}\n50\n{start_deg:.4}\n51\n{end_deg:.4}\n"
                ));
                emitted += 1;
            }
            CadEntity::Polyline {
                points,
                closed,
                layer,
            } => {
                if points.len() < 2 {
                    continue;
                }
                for p in points {
                    update_bbox(&mut min_xy, &mut max_xy, p[0], p[1]);
                }
                let flag = if *closed { 1 } else { 0 };
                dxf.push_str(&format!("0\nPOLYLINE\n8\n{layer}\n66\n1\n70\n{flag}\n"));
                for p in points {
                    dxf.push_str(&format!(
                        "0\nVERTEX\n8\n{layer}\n10\n{:.4}\n20\n{:.4}\n30\n0.0\n",
                        p[0], p[1]
                    ));
                }
                dxf.push_str(&format!("0\nSEQEND\n8\n{layer}\n"));
                emitted += 1;
            }
            CadEntity::Text {
                x,
                y,
                text,
                height,
                layer,
            } => {
                update_bbox(&mut min_xy, &mut max_xy, *x, *y);
                let clean_txt = text.replace(['\r', '\n'], " ");
                dxf.push_str(&format!(
                    "0\nTEXT\n8\n{layer}\n10\n{x:.4}\n20\n{y:.4}\n30\n0.0\n40\n{:.4}\n1\n{clean_txt}\n",
                    height.max(1.0)
                ));
                emitted += 1;
            }
            _ => {}
        }
    }
    dxf.push_str("0\nENDSEC\n0\nEOF\n");

    fs::write(&target, dxf).map_err(|e| format!("write dxf failed: {e}"))?;
    if !min_xy[0].is_finite() {
        min_xy = [0.0, 0.0];
        max_xy = [0.0, 0.0];
    }

    let preview_path = target.with_extension("jpg");
    if let Ok(jpg) = render_cad_preview_jpg(&expanded, min_xy, max_xy) {
        let _ = fs::write(&preview_path, jpg);
    }

    Ok(CadExportReport {
        dxf_path: target.to_string_lossy().to_string(),
        preview_jpg_path: preview_path.to_string_lossy().to_string(),
        entity_count: emitted,
        layer_count: layers.len(),
        bbox_min: min_xy,
        bbox_max: max_xy,
        warnings,
    })
}

pub fn extract_cad_blueprint_from_text(raw: &str) -> Result<CadBlueprint, String> {
    let trimmed = raw.trim();
    let json_slice = if let Some(start) = trimmed.find('{') {
        if let Some(end) = trimmed.rfind('}') {
            &trimmed[start..=end]
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    let val: Value =
        serde_json::from_str(json_slice).map_err(|e| format!("CAD JSON parse failed: {e}"))?;
    serde_json::from_value::<CadBlueprint>(val)
        .map_err(|e| format!("CAD blueprint schema error: {e}"))
}

// ---------- Pure-Rust SVG Style Normalizer, Quality Validator, Rasterizer & Brush ----------

#[derive(Debug, Clone)]
pub struct SvgStrokes {
    pub view_w: f64,
    pub view_h: f64,
    pub polylines: Vec<Vec<(f64, f64)>>,
}

fn draw_line_rgb(
    img: &mut RgbImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: Rgb<u8>,
    thickness: i32,
) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let dx = (x1 - x0).abs();
    let dy = (y1 - y0).abs();
    let steps = dx.max(dy).max(1);
    let r = (thickness - 1).max(0);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let px = (x0 as f64 + (x1 - x0) as f64 * t).round() as i32;
        let py = (y0 as f64 + (y1 - y0) as f64 * t).round() as i32;
        for oy in -r..=r {
            for ox in -r..=r {
                let nx = px + ox;
                let ny = py + oy;
                if nx >= 0 && nx < w && ny >= 0 && ny < h {
                    img.put_pixel(nx as u32, ny as u32, col);
                }
            }
        }
    }
}

fn extract_attr(tag: &str, name: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{name}={quote}");
        if let Some(idx) = tag.find(&needle) {
            let rest = &tag[idx + needle.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(rest[..end].to_string());
            }
        }
    }
    None
}

fn attr_f64(tag: &str, name: &str) -> Option<f64> {
    let raw = extract_attr(tag, name)?;
    let cleaned = raw
        .trim()
        .trim_end_matches("px")
        .trim_end_matches("mm")
        .trim();
    cleaned.parse::<f64>().ok()
}

fn sample_cubic(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    steps: usize,
    out: &mut Vec<(f64, f64)>,
) {
    let n = steps.max(4);
    for i in 1..=n {
        let t = (i as f64) / (n as f64);
        let u = 1.0 - t;
        let x = u * u * u * p0.0
            + 3.0 * u * u * t * p1.0
            + 3.0 * u * t * t * p2.0
            + t * t * t * p3.0;
        let y = u * u * u * p0.1
            + 3.0 * u * u * t * p1.1
            + 3.0 * u * t * t * p2.1
            + t * t * t * p3.1;
        out.push((x, y));
    }
}

fn sample_quad(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    steps: usize,
    out: &mut Vec<(f64, f64)>,
) {
    let n = steps.max(4);
    for i in 1..=n {
        let t = (i as f64) / (n as f64);
        let u = 1.0 - t;
        let x = u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0;
        let y = u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1;
        out.push((x, y));
    }
}

fn tokenize_svg_path(d: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in d.chars() {
        if ch.is_ascii_alphabetic() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else if ch.is_ascii_whitespace() || ch == ',' {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else if (ch == '-' || ch == '+')
            && !cur.is_empty()
            && !cur.ends_with('e')
            && !cur.ends_with('E')
        {
            tokens.push(std::mem::take(&mut cur));
            cur.push(ch);
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn parse_path_d(d: &str) -> Vec<Vec<(f64, f64)>> {
    let tokens = tokenize_svg_path(d);
    let mut strokes: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut cur_stroke: Vec<(f64, f64)> = Vec::new();
    let mut cur = (0.0f64, 0.0f64);
    let mut start = (0.0f64, 0.0f64);
    let mut cmd = '\0';
    let mut i = 0usize;

    let next_num = |idx: &mut usize| -> Option<f64> {
        let tok = tokens.get(*idx)?;
        let v = tok.parse::<f64>().ok()?;
        *idx += 1;
        Some(v)
    };

    while i < tokens.len() {
        let tok = &tokens[i];
        if tok.len() == 1 && tok.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
            cmd = tok.chars().next().unwrap();
            i += 1;
            if matches!(cmd, 'Z' | 'z') {
                if !cur_stroke.is_empty() {
                    cur_stroke.push(start);
                    cur = start;
                    strokes.push(std::mem::take(&mut cur_stroke));
                }
                continue;
            }
        }
        match cmd {
            'M' | 'm' => {
                let (Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i)) else {
                    break;
                };
                if cur_stroke.len() >= 2 {
                    strokes.push(std::mem::take(&mut cur_stroke));
                } else {
                    cur_stroke.clear();
                }
                cur = if cmd == 'm' {
                    (cur.0 + x, cur.1 + y)
                } else {
                    (x, y)
                };
                start = cur;
                cur_stroke.push(cur);
                cmd = if cmd == 'm' { 'l' } else { 'L' };
            }
            'L' | 'l' => {
                let (Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i)) else {
                    break;
                };
                cur = if cmd == 'l' {
                    (cur.0 + x, cur.1 + y)
                } else {
                    (x, y)
                };
                cur_stroke.push(cur);
            }
            'H' | 'h' => {
                let Some(x) = next_num(&mut i) else { break };
                cur.0 = if cmd == 'h' { cur.0 + x } else { x };
                cur_stroke.push(cur);
            }
            'V' | 'v' => {
                let Some(y) = next_num(&mut i) else { break };
                cur.1 = if cmd == 'v' { cur.1 + y } else { y };
                cur_stroke.push(cur);
            }
            'C' | 'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                ) else {
                    break;
                };
                let (p1, p2, p3) = if cmd == 'c' {
                    (
                        (cur.0 + x1, cur.1 + y1),
                        (cur.0 + x2, cur.1 + y2),
                        (cur.0 + x3, cur.1 + y3),
                    )
                } else {
                    ((x1, y1), (x2, y2), (x3, y3))
                };
                sample_cubic(cur, p1, p2, p3, 14, &mut cur_stroke);
                cur = p3;
            }
            'Q' | 'q' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2)) = (
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                ) else {
                    break;
                };
                let (p1, p2) = if cmd == 'q' {
                    ((cur.0 + x1, cur.1 + y1), (cur.0 + x2, cur.1 + y2))
                } else {
                    ((x1, y1), (x2, y2))
                };
                sample_quad(cur, p1, p2, 10, &mut cur_stroke);
                cur = p2;
            }
            _ => {
                i += 1;
            }
        }
    }
    if cur_stroke.len() >= 2 {
        strokes.push(cur_stroke);
    }
    strokes
}

/// Parse `<svg>` markup into normalized smooth polylines for raster preview and Win32 brush drawing.
pub fn parse_svg_to_strokes(svg: &str) -> Result<SvgStrokes, String> {
    let mut view_w = 512.0f64;
    let mut view_h = 512.0f64;
    let mut polylines: Vec<Vec<(f64, f64)>> = Vec::new();

    for seg in svg.split('<').skip(1) {
        let Some(tag_end) = seg.find('>') else {
            continue;
        };
        let tag = seg[..tag_end].trim();
        let name = tag
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches('/')
            .to_ascii_lowercase();

        match name.as_str() {
            "svg" => {
                if let Some(vb) = extract_attr(tag, "viewBox") {
                    let nums: Vec<f64> = vb
                        .split(|c: char| c.is_ascii_whitespace() || c == ',')
                        .filter_map(|s| s.parse::<f64>().ok())
                        .collect();
                    if nums.len() == 4 && nums[2] > 1.0 && nums[3] > 1.0 {
                        view_w = nums[2];
                        view_h = nums[3];
                    }
                } else {
                    if let Some(w) = attr_f64(tag, "width") {
                        if w > 1.0 {
                            view_w = w;
                        }
                    }
                    if let Some(h) = attr_f64(tag, "height") {
                        if h > 1.0 {
                            view_h = h;
                        }
                    }
                }
            }
            "path" => {
                if let Some(d) = extract_attr(tag, "d") {
                    polylines.extend(parse_path_d(&d));
                }
            }
            "line" => {
                if let (Some(x1), Some(y1), Some(x2), Some(y2)) = (
                    attr_f64(tag, "x1"),
                    attr_f64(tag, "y1"),
                    attr_f64(tag, "x2"),
                    attr_f64(tag, "y2"),
                ) {
                    polylines.push(vec![(x1, y1), (x2, y2)]);
                }
            }
            "rect" => {
                let x = attr_f64(tag, "x").unwrap_or(0.0);
                let y = attr_f64(tag, "y").unwrap_or(0.0);
                if let (Some(w), Some(h)) = (attr_f64(tag, "width"), attr_f64(tag, "height")) {
                    if w > 0.0 && h > 0.0 && !(w >= view_w * 0.98 && h >= view_h * 0.98) {
                        polylines.push(vec![
                            (x, y),
                            (x + w, y),
                            (x + w, y + h),
                            (x, y + h),
                            (x, y),
                        ]);
                    }
                }
            }
            "circle" => {
                if let (Some(cx), Some(cy), Some(r)) = (
                    attr_f64(tag, "cx"),
                    attr_f64(tag, "cy"),
                    attr_f64(tag, "r"),
                ) {
                    if r > 0.0 {
                        let segs = 36;
                        let mut pts = Vec::with_capacity(segs + 1);
                        for k in 0..=segs {
                            let ang = 2.0 * PI * (k as f64) / (segs as f64);
                            pts.push((cx + r * ang.cos(), cy + r * ang.sin()));
                        }
                        polylines.push(pts);
                    }
                }
            }
            "ellipse" => {
                if let (Some(cx), Some(cy), Some(rx), Some(ry)) = (
                    attr_f64(tag, "cx"),
                    attr_f64(tag, "cy"),
                    attr_f64(tag, "rx"),
                    attr_f64(tag, "ry"),
                ) {
                    if rx > 0.0 && ry > 0.0 {
                        let segs = 36;
                        let mut pts = Vec::with_capacity(segs + 1);
                        for k in 0..=segs {
                            let ang = 2.0 * PI * (k as f64) / (segs as f64);
                            pts.push((cx + rx * ang.cos(), cy + ry * ang.sin()));
                        }
                        polylines.push(pts);
                    }
                }
            }
            "polyline" | "polygon" => {
                if let Some(raw_pts) = extract_attr(tag, "points") {
                    let nums: Vec<f64> = raw_pts
                        .split(|c: char| c.is_ascii_whitespace() || c == ',')
                        .filter_map(|s| s.parse::<f64>().ok())
                        .collect();
                    let mut pts = Vec::new();
                    let (pairs, _) = nums.as_chunks::<2>();
                    for &[x, y] in pairs {
                        pts.push((x, y));
                    }
                    if name == "polygon" && pts.len() >= 2 {
                        pts.push(pts[0]);
                    }
                    if pts.len() >= 2 {
                        polylines.push(pts);
                    }
                }
            }
            _ => {}
        }
    }

    if polylines.is_empty() {
        return Err("No drawable SVG geometry found".into());
    }
    Ok(SvgStrokes {
        view_w,
        view_h,
        polylines,
    })
}

/// Validate SVG geometry bounds so wild out-of-canvas coordinates (e.g. -48 or 300 in 256px) trigger automatic retry.
pub fn validate_svg_quality(strokes: &SvgStrokes) -> Result<(), String> {
    let mut oob = 0usize;
    let mut total = 0usize;
    for pl in &strokes.polylines {
        for &(x, y) in pl {
            total += 1;
            if x < -strokes.view_w * 0.05
                || x > strokes.view_w * 1.05
                || y < -strokes.view_h * 0.05
                || y > strokes.view_h * 1.05
            {
                oob += 1;
            }
        }
    }
    if total < 6 {
        return Err("SVG has too few geometric points".into());
    }
    if oob > 0 {
        return Err(format!(
            "SVG contains {oob}/{total} out-of-bounds coordinates outside viewBox 0..{}x{}",
            strokes.view_w, strokes.view_h
        ));
    }
    Ok(())
}

/// Inject clean white canvas + crisp line-art CSS so saved SVGs never render as solid black blobs.
pub fn normalize_svg_presentation(svg: &str) -> String {
    let Some(open_end) = svg.find('>') else {
        return svg.to_string();
    };
    let head = &svg[..=open_end];
    let body = &svg[open_end + 1..];
    let fixed_head = if head.contains("xmlns=") {
        head.to_string()
    } else {
        head.replacen("<svg", "<svg xmlns=\"http://www.w3.org/2000/svg\"", 1)
    };
    let style_block = "<style>path,circle,ellipse,rect,line,polyline,polygon{fill:none;stroke:#1e293b;stroke-width:3.2;stroke-linecap:round;stroke-linejoin:round;}</style><rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" stroke=\"none\"/>";
    if body.contains("<style>") {
        format!("{fixed_head}{body}")
    } else {
        format!("{fixed_head}\n  {style_block}\n{body}")
    }
}

/// Render parsed SVG strokes to an offscreen 512x512 JPEG for visual self-critique by the VLM.
pub fn render_svg_preview_jpg(strokes: &SvgStrokes) -> Result<Vec<u8>, String> {
    let size = 512u32;
    let mut img = RgbImage::from_pixel(size, size, Rgb([252, 252, 253]));
    let scale = (size as f64 - 40.0) / strokes.view_w.max(strokes.view_h).max(1.0);
    let off_x = (size as f64 - strokes.view_w * scale) * 0.5;
    let off_y = (size as f64 - strokes.view_h * scale) * 0.5;
    let ink = Rgb([24, 34, 48]);
    for pl in &strokes.polylines {
        for win in pl.windows(2) {
            let x0 = (off_x + win[0].0 * scale).round() as i32;
            let y0 = (off_y + win[0].1 * scale).round() as i32;
            let x1 = (off_x + win[1].0 * scale).round() as i32;
            let y1 = (off_y + win[1].1 * scale).round() as i32;
            draw_line_rgb(&mut img, x0, y0, x1, y1, ink, 2);
        }
    }
    let mut out = Vec::new();
    let mut cur = Cursor::new(&mut out);
    JpegEncoder::new_with_quality(&mut cur, 88)
        .encode(img.as_raw(), size, size, ColorType::Rgb8.into())
        .map_err(|e| format!("encode svg preview failed: {e}"))?;
    Ok(out)
}

pub fn save_svg_artifact(svg: &str, name_hint: &str) -> Result<String, String> {
    let dir = default_drawings_output_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("create drawings dir failed: {e}"))?;
    let safe: String = name_hint
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(24)
        .collect();
    let stem = if safe.trim_matches('_').is_empty() {
        "sketch".to_string()
    } else {
        safe
    };
    let clean_svg = normalize_svg_presentation(svg);
    let path = dir.join(format!("{stem}_{}.svg", timestamp_slug()));
    fs::write(&path, &clean_svg).map_err(|e| format!("write svg failed: {e}"))?;
    if let Ok(strokes) = parse_svg_to_strokes(&clean_svg) {
        if let Ok(jpg) = render_svg_preview_jpg(&strokes) {
            let _ = fs::write(path.with_extension("jpg"), jpg);
        }
    }
    Ok(path.to_string_lossy().to_string())
}

pub fn draw_svg_on_screen_rect(
    svg: &str,
    canvas_x: i32,
    canvas_y: i32,
    canvas_w: i32,
    canvas_h: i32,
    dry_run: bool,
) -> Result<(usize, usize), String> {
    let parsed = parse_svg_to_strokes(svg)?;
    let scale = (canvas_w.max(32) as f64 / parsed.view_w.max(1.0))
        .min(canvas_h.max(32) as f64 / parsed.view_h.max(1.0));
    let off_x = canvas_x as f64 + (canvas_w as f64 - parsed.view_w * scale) * 0.5;
    let off_y = canvas_y as f64 + (canvas_h as f64 - parsed.view_h * scale) * 0.5;

    let mut total_points = 0usize;
    for stroke in &parsed.polylines {
        let mut screen_pts: Vec<(i32, i32)> = Vec::with_capacity(stroke.len());
        for &(x, y) in stroke {
            let sx = (off_x + x * scale).round() as i32;
            let sy = (off_y + y * scale).round() as i32;
            if let Some(&(lx, ly)) = screen_pts.last() {
                if (sx - lx).abs() < 2 && (sy - ly).abs() < 2 {
                    continue;
                }
            }
            screen_pts.push((sx, sy));
        }
        if screen_pts.len() >= 2 {
            total_points += screen_pts.len();
            if !dry_run {
                execute_stroke_polyline(&screen_pts)?;
            }
        }
    }
    Ok((parsed.polylines.len(), total_points))
}

pub fn extract_svg_from_text(raw: &str) -> Option<String> {
    let start = raw.find("<svg")?;
    let end = raw.rfind("</svg>")?;
    if end > start {
        Some(raw[start..end + 6].to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxf_generator_expands_parametric_corner_holes_and_dimensions() {
        let bp = CadBlueprint {
            title: "baseplate_150x100".into(),
            units: "mm".into(),
            layers: vec![CadLayer {
                name: "OUTLINE".into(),
                color: 7,
            }],
            entities: vec![
                CadEntity::Rect {
                    x: 0.0,
                    y: 0.0,
                    w: 150.0,
                    h: 100.0,
                    layer: "OUTLINE".into(),
                },
                CadEntity::CornerHoles {
                    x: 0.0,
                    y: 0.0,
                    w: 150.0,
                    h: 100.0,
                    inset_x: 15.0,
                    inset_y: 15.0,
                    r: 6.0,
                    layer: "HOLES".into(),
                },
                CadEntity::Circle {
                    cx: 75.0,
                    cy: 50.0,
                    r: 20.0,
                    layer: "HOLES".into(),
                },
                CadEntity::CenterCross {
                    cx: 75.0,
                    cy: 50.0,
                    len_x: 160.0,
                    len_y: 110.0,
                    layer: "CENTER".into(),
                },
                CadEntity::Dimension {
                    x1: 0.0,
                    y1: 100.0,
                    x2: 150.0,
                    y2: 100.0,
                    offset: 14.0,
                    label: "150mm".into(),
                    layer: "DIM".into(),
                },
            ],
        };
        let tmp = std::env::temp_dir().join("yu_control_test_parametric.dxf");
        let rep = write_blueprint_to_dxf(&bp, Some(&tmp)).expect("write dxf");
        assert!(rep.entity_count >= 18);
        let content = fs::read_to_string(&tmp).expect("read dxf");
        assert!(content.contains("15.0000"));
        assert!(content.contains("135.0000"));
        assert!(content.contains("85.0000"));
        assert!(content.contains("20.0000"));
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(tmp.with_extension("jpg"));
    }

    #[test]
    fn svg_quality_validator_rejects_oob_and_normalizes_style() {
        let bad = r#"<svg viewBox="0 0 256 256"><path d="M -50 10 L 320 200"/></svg>"#;
        let bad_strokes = parse_svg_to_strokes(bad).expect("parse bad");
        assert!(validate_svg_quality(&bad_strokes).is_err());

        let good = r#"<svg viewBox="0 0 256 256"><circle cx="128" cy="128" r="60"/><path d="M 90 140 Q 128 170 166 140"/></svg>"#;
        let good_strokes = parse_svg_to_strokes(good).expect("parse good");
        assert!(validate_svg_quality(&good_strokes).is_ok());
        let styled = normalize_svg_presentation(good);
        assert!(styled.contains("fill:none;stroke:#1e293b"));
        let jpg = render_svg_preview_jpg(&good_strokes).expect("render preview");
        assert!(jpg.len() > 1000);
    }
}
