use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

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
}

fn default_text_height() -> f64 {
    25.0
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
    pub entity_count: usize,
    pub layer_count: usize,
    pub bbox_min: [f64; 2],
    pub bbox_max: [f64; 2],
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

/// Generate a standard AC1009 (R12) DXF file compatible with AutoCAD, SketchUp, FreeCAD, and LibreCAD.
pub fn write_blueprint_to_dxf(
    blueprint: &CadBlueprint,
    out_path: Option<&Path>,
) -> Result<CadExportReport, String> {
    if blueprint.entities.is_empty() {
        return Err("CAD blueprint contains zero entities".into());
    }
    let target = match out_path {
        Some(p) => p.to_path_buf(),
        None => {
            let dir = default_cad_output_dir();
            fs::create_dir_all(&dir).map_err(|e| format!("create cad dir failed: {e}"))?;
            let safe_title: String = blueprint
                .title
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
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

    let mut dxf = String::with_capacity(4096);
    dxf.push_str("0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n");

    // TABLES -> LAYER
    dxf.push_str("0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n");
    let mut layers = blueprint.layers.clone();
    if !layers.iter().any(|l| l.name == "0") {
        layers.insert(0, CadLayer { name: "0".into(), color: 7 });
    }
    dxf.push_str(&format!("70\n{}\n", layers.len()));
    for layer in &layers {
        dxf.push_str(&format!(
            "0\nLAYER\n2\n{}\n70\n0\n62\n{}\n6\nCONTINUOUS\n",
            layer.name,
            layer.color.clamp(1, 255)
        ));
    }
    dxf.push_str("0\nENDTAB\n0\nENDSEC\n");

    // ENTITIES
    dxf.push_str("0\nSECTION\n2\nENTITIES\n");
    let mut emitted = 0usize;
    for ent in &blueprint.entities {
        match ent {
            CadEntity::Line { x1, y1, x2, y2, layer } => {
                update_bbox(&mut min_xy, &mut max_xy, *x1, *y1);
                update_bbox(&mut min_xy, &mut max_xy, *x2, *y2);
                dxf.push_str(&format!(
                    "0\nLINE\n8\n{layer}\n10\n{x1:.4}\n20\n{y1:.4}\n30\n0.0\n11\n{x2:.4}\n21\n{y2:.4}\n31\n0.0\n"
                ));
                emitted += 1;
            }
            CadEntity::Rect { x, y, w, h, layer } => {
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
        }
    }
    dxf.push_str("0\nENDSEC\n0\nEOF\n");

    fs::write(&target, dxf).map_err(|e| format!("write dxf failed: {e}"))?;
    if !min_xy[0].is_finite() {
        min_xy = [0.0, 0.0];
        max_xy = [0.0, 0.0];
    }
    Ok(CadExportReport {
        dxf_path: target.to_string_lossy().to_string(),
        entity_count: emitted,
        layer_count: layers.len(),
        bbox_min: min_xy,
        bbox_max: max_xy,
    })
}

/// Extract JSON CAD blueprint from raw LLM output (supports markdown fenced JSON blocks).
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

// ---------- Pure-Rust SVG Bezier Stroke Parser & Canvas Drawer ----------

#[derive(Debug, Clone)]
pub struct SvgStrokes {
    pub view_w: f64,
    pub view_h: f64,
    pub polylines: Vec<Vec<(f64, f64)>>,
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
    let chars: Vec<char> = d.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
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
        i += 1;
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
                cur = if cmd == 'm' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                start = cur;
                cur_stroke.push(cur);
                cmd = if cmd == 'm' { 'l' } else { 'L' };
            }
            'L' | 'l' => {
                let (Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i)) else {
                    break;
                };
                cur = if cmd == 'l' { (cur.0 + x, cur.1 + y) } else { (x, y) };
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

/// Parse `<svg>` markup into normalized smooth polylines for Win32 canvas drawing.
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
                    if w > 0.0 && h > 0.0 {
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

pub fn save_svg_artifact(svg: &str, name_hint: &str) -> Result<String, String> {
    let dir = default_drawings_output_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("create drawings dir failed: {e}"))?;
    let safe: String = name_hint
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .take(24)
        .collect();
    let stem = if safe.trim_matches('_').is_empty() {
        "sketch".to_string()
    } else {
        safe
    };
    let path = dir.join(format!("{stem}_{}.svg", timestamp_slug()));
    fs::write(&path, svg).map_err(|e| format!("write svg failed: {e}"))?;
    Ok(path.to_string_lossy().to_string())
}

/// Render parsed SVG strokes smoothly onto a target screen rectangle via Win32 SendInput.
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
    fn dxf_generator_writes_valid_r12_geometry() {
        let bp = CadBlueprint {
            title: "flange_demo".into(),
            units: "mm".into(),
            layers: vec![CadLayer {
                name: "OUTLINE".into(),
                color: 1,
            }],
            entities: vec![
                CadEntity::Rect {
                    x: 0.0,
                    y: 0.0,
                    w: 120.0,
                    h: 80.0,
                    layer: "OUTLINE".into(),
                },
                CadEntity::Circle {
                    cx: 60.0,
                    cy: 40.0,
                    r: 20.0,
                    layer: "OUTLINE".into(),
                },
                CadEntity::Text {
                    x: 10.0,
                    y: 90.0,
                    text: "FLANGE 120x80".into(),
                    height: 8.0,
                    layer: "OUTLINE".into(),
                },
            ],
        };
        let tmp = std::env::temp_dir().join("yu_control_test_flange.dxf");
        let rep = write_blueprint_to_dxf(&bp, Some(&tmp)).expect("write dxf");
        assert_eq!(rep.entity_count, 3);
        let content = fs::read_to_string(&tmp).expect("read dxf");
        assert!(content.contains("AC1009"));
        assert!(content.contains("CIRCLE"));
        assert!(content.contains("POLYLINE"));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn svg_bezier_parser_samples_curves_and_primitives() {
        let svg = r#"<svg viewBox="0 0 200 200"><path d="M 10 10 C 60 10, 140 190, 190 190 Z"/><circle cx="100" cy="100" r="40"/></svg>"#;
        let parsed = parse_svg_to_strokes(svg).expect("parse svg");
        assert_eq!(parsed.polylines.len(), 2);
        assert!(parsed.polylines[0].len() >= 14);
        assert!(parsed.polylines[1].len() >= 36);

        let (strokes, pts) = draw_svg_on_screen_rect(svg, 400, 200, 500, 500, true).expect("dry draw");
        assert_eq!(strokes, 2);
        assert!(pts >= 40);
    }
}
