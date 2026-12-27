use std::collections::VecDeque;
use std::fs;
use std::path::Path;

use image::{DynamicImage, GenericImageView};
use serde::Serialize;

use crate::cad_draw_engine::{
    draw_svg_on_screen_rect, normalize_svg_presentation, parse_svg_to_strokes,
    render_svg_preview_jpg, save_svg_artifact,
};

#[derive(Debug, Clone, Serialize)]
pub struct VectorizeReport {
    pub svg_path: String,
    pub preview_jpg_path: String,
    pub stroke_count: usize,
    pub total_points: usize,
    pub width: u32,
    pub height: u32,
}

fn gaussian_blur_3x3(gray: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    let k = match (dx.abs(), dy.abs()) {
                        (0, 0) => 4.0,
                        (0, 1) | (1, 0) => 2.0,
                        _ => 1.0,
                    };
                    sum += gray[ny * w + nx] * k;
                    wsum += k;
                }
            }
            out[y * w + x] = sum / wsum;
        }
    }
    out
}

/// Pure-Rust Canny edge detector (Sobel + NMS + double-threshold hysteresis).
fn detect_edges_binary(gray: &[f32], w: usize, h: usize, line_art_mode: bool) -> Vec<u8> {
    let blurred = gaussian_blur_3x3(gray, w, h);

    // If image is bright-background line art, dark ink thresholding yields cleaner strokes than double-edge Sobel
    if line_art_mode {
        let mut bin = vec![0u8; w * h];
        for (i, &v) in blurred.iter().enumerate() {
            if v < 150.0 {
                bin[i] = 1;
            }
        }
        return bin;
    }

    let mut mag = vec![0.0f32; w * h];
    let mut dir = vec![0u8; w * h];
    let mut max_mag = 1.0f32;

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let p = |ox: isize, oy: isize| -> f32 {
                blurred[((y as isize + oy) as usize) * w + ((x as isize + ox) as usize)]
            };
            let gx = -p(-1, -1) + p(1, -1) - 2.0 * p(-1, 0) + 2.0 * p(1, 0) - p(-1, 1) + p(1, 1);
            let gy = -p(-1, -1) - 2.0 * p(0, -1) - p(1, -1) + p(-1, 1) + 2.0 * p(0, 1) + p(1, 1);
            let m = (gx * gx + gy * gy).sqrt();
            mag[y * w + x] = m;
            if m > max_mag {
                max_mag = m;
            }
            let mut ang = gy.atan2(gx).to_degrees();
            if ang < 0.0 {
                ang += 180.0;
            }
            dir[y * w + x] = if !(22.5..157.5).contains(&ang) {
                0 // horizontal
            } else if ang < 67.5 {
                1 // diag 45
            } else if ang < 112.5 {
                2 // vertical
            } else {
                3 // diag 135
            };
        }
    }

    // Non-maximum suppression
    let mut nms = vec![0.0f32; w * h];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            let m = mag[idx];
            let (a, b) = match dir[idx] {
                0 => (mag[idx - 1], mag[idx + 1]),
                1 => (mag[(y - 1) * w + x + 1], mag[(y + 1) * w + x - 1]),
                2 => (mag[(y - 1) * w + x], mag[(y + 1) * w + x]),
                _ => (mag[(y - 1) * w + x - 1], mag[(y + 1) * w + x + 1]),
            };
            if m >= a && m >= b {
                nms[idx] = m;
            }
        }
    }

    // Hysteresis thresholding
    let high = (max_mag * 0.18).max(28.0);
    let low = high * 0.45;
    let mut edge = vec![0u8; w * h];
    let mut q = VecDeque::new();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if nms[idx] >= high {
                edge[idx] = 1;
                q.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = q.pop_front() {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx >= 1 && nx < (w as i32 - 1) && ny >= 1 && ny < (h as i32 - 1) {
                    let nidx = (ny as usize) * w + (nx as usize);
                    if edge[nidx] == 0 && nms[nidx] >= low {
                        edge[nidx] = 1;
                        q.push_back((nx as usize, ny as usize));
                    }
                }
            }
        }
    }
    edge
}

/// Zhang-Suen single-pixel skeleton thinning for crisp drawable strokes.
fn zhang_suen_thinning(mut img: Vec<u8>, w: usize, h: usize) -> Vec<u8> {
    let mut to_remove = Vec::with_capacity(512);
    for _iter in 0..24 {
        let mut changed = false;
        for step in 0..2 {
            to_remove.clear();
            for y in 1..(h - 1) {
                for x in 1..(w - 1) {
                    let idx = y * w + x;
                    if img[idx] == 0 {
                        continue;
                    }
                    let p2 = img[(y - 1) * w + x];
                    let p3 = img[(y - 1) * w + x + 1];
                    let p4 = img[y * w + x + 1];
                    let p5 = img[(y + 1) * w + x + 1];
                    let p6 = img[(y + 1) * w + x];
                    let p7 = img[(y + 1) * w + x - 1];
                    let p8 = img[y * w + x - 1];
                    let p9 = img[(y - 1) * w + x - 1];

                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2];
                    let mut a = 0u8;
                    for pair in ring.windows(2) {
                        if pair[0] == 0 && pair[1] == 1 {
                            a += 1;
                        }
                    }
                    if a != 1 {
                        continue;
                    }
                    let cond = if step == 0 {
                        (p2 * p4 * p6 == 0) && (p4 * p6 * p8 == 0)
                    } else {
                        (p2 * p4 * p8 == 0) && (p2 * p6 * p8 == 0)
                    };
                    if cond {
                        to_remove.push(idx);
                    }
                }
            }
            if !to_remove.is_empty() {
                changed = true;
                for &idx in &to_remove {
                    img[idx] = 0;
                }
            }
        }
        if !changed {
            break;
        }
    }
    img
}

fn perp_dist(pt: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-9 {
        return ((pt.0 - a.0).powi(2) + (pt.1 - a.1).powi(2)).sqrt();
    }
    let t = (((pt.0 - a.0) * dx + (pt.1 - a.1) * dy) / len_sq).clamp(0.0, 1.0);
    let proj_x = a.0 + t * dx;
    let proj_y = a.1 + t * dy;
    ((pt.0 - proj_x).powi(2) + (pt.1 - proj_y).powi(2)).sqrt()
}

fn douglas_peucker(pts: &[(f64, f64)], eps: f64) -> Vec<(f64, f64)> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut max_d = 0.0f64;
    let mut max_idx = 0usize;
    let first = pts[0];
    let last = pts[pts.len() - 1];
    for (i, &pt) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = perp_dist(pt, first, last);
        if d > max_d {
            max_d = d;
            max_idx = i;
        }
    }
    if max_d > eps {
        let mut left = douglas_peucker(&pts[..=max_idx], eps);
        let right = douglas_peucker(&pts[max_idx..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![first, last]
    }
}

fn chaikin_smooth(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 2);
    out.push(pts[0]);
    for win in pts.windows(2) {
        let (x0, y0) = win[0];
        let (x1, y1) = win[1];
        out.push((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1));
        out.push((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1));
    }
    out.push(pts[pts.len() - 1]);
    out
}

/// Trace connected skeleton pixels into ordered smooth vector strokes (major contours first).
fn trace_skeleton_strokes(skel: &[u8], w: usize, h: usize, max_strokes: usize) -> Vec<Vec<(f64, f64)>> {
    let mut visited = vec![false; w * h];
    let dirs: [(i32, i32); 8] = [
        (1, 0),
        (0, 1),
        (-1, 0),
        (0, -1),
        (1, 1),
        (-1, 1),
        (-1, -1),
        (1, -1),
    ];

    let neighbor_count = |x: usize, y: usize| -> usize {
        let mut cnt = 0;
        for &(dx, dy) in &dirs {
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 && skel[(ny as usize) * w + (nx as usize)] == 1 {
                cnt += 1;
            }
        }
        cnt
    };

    let mut seeds = Vec::new();
    // Pass 1: endpoints (degree 1) produce longest clean open strokes
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            if skel[y * w + x] == 1 && neighbor_count(x, y) == 1 {
                seeds.push((x, y));
            }
        }
    }
    // Pass 2: remaining pixels (closed loops / junctions)
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            if skel[y * w + x] == 1 && neighbor_count(x, y) != 1 {
                seeds.push((x, y));
            }
        }
    }

    let mut strokes: Vec<Vec<(f64, f64)>> = Vec::new();
    for (sx, sy) in seeds {
        let sidx = sy * w + sx;
        if visited[sidx] {
            continue;
        }
        let mut path = Vec::new();
        let mut cx = sx;
        let mut cy = sy;
        visited[sidx] = true;
        path.push((cx as f64, cy as f64));

        loop {
            let mut next_pt = None;
            for &(dx, dy) in &dirs {
                let nx = cx as i32 + dx;
                let ny = cy as i32 + dy;
                if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                    let nidx = (ny as usize) * w + (nx as usize);
                    if skel[nidx] == 1 && !visited[nidx] {
                        next_pt = Some((nx as usize, ny as usize, nidx));
                        break;
                    }
                }
            }
            if let Some((nx, ny, nidx)) = next_pt {
                visited[nidx] = true;
                cx = nx;
                cy = ny;
                path.push((cx as f64, cy as f64));
            } else {
                break;
            }
        }

        if path.len() >= 5 {
            let simp = douglas_peucker(&path, 1.35);
            let smooth = chaikin_smooth(&simp);
            if smooth.len() >= 2 {
                strokes.push(smooth);
            }
        }
    }

    // Sort longest major contours first so drawing looks natural and human-like
    strokes.sort_by_key(|a| std::cmp::Reverse(a.len()));
    strokes.truncate(max_strokes);
    strokes
}

fn strokes_to_svg(strokes: &[Vec<(f64, f64)>], w: u32, h: u32) -> String {
    let mut svg = format!("<svg viewBox=\"0 0 {w} {h}\">\n");
    for pl in strokes {
        if pl.len() < 2 {
            continue;
        }
        svg.push_str("  <path d=\"");
        for (i, &(x, y)) in pl.iter().enumerate() {
            if i == 0 {
                svg.push_str(&format!("M {x:.1} {y:.1}"));
            } else {
                svg.push_str(&format!(" L {x:.1} {y:.1}"));
            }
        }
        svg.push_str("\"/>\n");
    }
    svg.push_str("</svg>");
    normalize_svg_presentation(&svg)
}

/// Convert any image file (illustration, portrait, blueprint, sketch) into ordered vector strokes,
/// save `.svg` + `.jpg` preview, and optionally draw onto a target screen canvas.
pub fn vectorize_image_file(
    image_path: &Path,
    max_edge: u32,
    max_strokes: usize,
    canvas_rect: Option<(i32, i32, i32, i32)>,
    dry_run: bool,
) -> Result<VectorizeReport, String> {
    let dyn_img: DynamicImage = image::open(image_path)
        .map_err(|e| format!("open image failed ({}): {e}", image_path.display()))?;
    let (ow, oh) = dyn_img.dimensions();
    let target_edge = max_edge.clamp(128, 512);
    let scale = (target_edge as f64) / (ow.max(oh).max(1) as f64);
    let nw = ((ow as f64 * scale).round() as u32).max(32);
    let nh = ((oh as f64 * scale).round() as u32).max(32);

    let gray_img = dyn_img
        .resize_exact(nw, nh, image::imageops::FilterType::Triangle)
        .to_luma8();
    let gray_f32: Vec<f32> = gray_img.as_raw().iter().map(|&b| b as f32).collect();

    // Auto-detect white-background line art (>75% bright pixels)
    let bright_ratio =
        gray_f32.iter().filter(|&&v| v > 225.0).count() as f32 / (gray_f32.len().max(1) as f32);
    let is_line_art = bright_ratio > 0.72;

    let edges = detect_edges_binary(&gray_f32, nw as usize, nh as usize, is_line_art);
    let skel = zhang_suen_thinning(edges, nw as usize, nh as usize);
    let strokes = trace_skeleton_strokes(&skel, nw as usize, nh as usize, max_strokes.clamp(10, 400));
    if strokes.is_empty() {
        return Err("No extractable vector contours found in image".into());
    }

    let total_points: usize = strokes.iter().map(Vec::len).sum();
    let svg = strokes_to_svg(&strokes, nw, nh);
    let stem = image_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("traced");
    let svg_path = save_svg_artifact(&svg, &format!("trace_{stem}"))?;
    let preview_path = Path::new(&svg_path).with_extension("jpg");
    if let Ok(parsed) = parse_svg_to_strokes(&svg) {
        if let Ok(jpg) = render_svg_preview_jpg(&parsed) {
            let _ = fs::write(&preview_path, jpg);
        }
    }

    if let Some((cx, cy, cw, ch)) = canvas_rect {
        let _ = draw_svg_on_screen_rect(&svg, cx, cy, cw, ch, dry_run)?;
    }

    Ok(VectorizeReport {
        svg_path,
        preview_jpg_path: preview_path.to_string_lossy().to_string(),
        stroke_count: strokes.len(),
        total_points,
        width: nw,
        height: nh,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn image_vectorizer_extracts_clean_skeleton_strokes_from_raster() {
        let mut img = RgbImage::from_pixel(160, 160, Rgb([250, 250, 250]));
        // Draw a crisp dark circle + diagonal stroke
        for deg in 0..360 {
            let a = (deg as f64).to_radians();
            let x = (80.0 + 48.0 * a.cos()).round() as u32;
            let y = (80.0 + 48.0 * a.sin()).round() as u32;
            for oy in 0..2 {
                for ox in 0..2 {
                    if x + ox < 160 && y + oy < 160 {
                        img.put_pixel(x + ox, y + oy, Rgb([20, 20, 20]));
                    }
                }
            }
        }
        let tmp = std::env::temp_dir().join("yu_vec_test_circle.png");
        img.save(&tmp).expect("save synth png");
        let rep = vectorize_image_file(&tmp, 160, 64, None, true).expect("vectorize");
        assert!(rep.stroke_count >= 1);
        assert!(rep.total_points >= 12);
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(&rep.svg_path);
        let _ = fs::remove_file(&rep.preview_jpg_path);
    }
}
