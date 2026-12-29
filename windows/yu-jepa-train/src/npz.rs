//! Pure-Rust `.npz` (ZIP + Deflate + NumPy `.npy` f16/f32) loader and desktop trajectory dataset builder.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use flate2::read::DeflateDecoder;
use serde::Deserialize;

use crate::action::{encode_action_vec, is_non_gui_action, ACTION_DIM};
use crate::nn::{l2_normalize_slice, SeededRng};

#[derive(Debug, Clone)]
pub struct TransitionSample {
    pub z_pre: Vec<f32>,
    pub z_post: Vec<f32>,
    pub action: String,
    pub action_vec: [f32; ACTION_DIM],
    pub is_real: bool,
}

#[derive(Debug, Deserialize)]
struct TrajectoryMeta {
    #[serde(default)]
    action: String,
    #[serde(default = "default_true")]
    ok: bool,
    #[serde(default)]
    vec_file: String,
}

fn default_true() -> bool {
    true
}

/// Convert IEEE-754 half-precision (`f16`) bits into `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut e = 127 - 14;
        let mut f = frac;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (frac << 13))
}

/// Parse a 1D/ND NumPy `.npy` buffer (`<f2` float16 or `<f4` float32) into `Vec<f32>`.
pub fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("invalid .npy magic header".into());
    }
    let major = bytes[6];
    let (hdr_len, data_start) = match major {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (len, 10 + len)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("truncated .npy v2 header".into());
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12 + len)
        }
        _ => return Err(format!("unsupported .npy major version {major}")),
    };
    if data_start > bytes.len() {
        return Err("truncated .npy header payload".into());
    }
    let header_str = std::str::from_utf8(&bytes[data_start - hdr_len..data_start])
        .map_err(|_| "non-UTF8 .npy header".to_string())?;
    let payload = &bytes[data_start..];

    if header_str.contains("'<f2'") || header_str.contains("\"<f2\"") {
        if !payload.len().is_multiple_of(2) {
            return Err("odd byte length for float16 .npy".into());
        }
        let mut out = Vec::with_capacity(payload.len() / 2);
        for &chunk in payload.as_chunks::<2>().0 {
            out.push(f16_to_f32(u16::from_le_bytes(chunk)));
        }
        Ok(out)
    } else if header_str.contains("'<f4'") || header_str.contains("\"<f4\"") {
        if !payload.len().is_multiple_of(4) {
            return Err("invalid byte length for float32 .npy".into());
        }
        let mut out = Vec::with_capacity(payload.len() / 4);
        for &chunk in payload.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    } else {
        Err(format!("unsupported .npy dtype in header: {header_str}"))
    }
}

/// Minimal pure-Rust ZIP reader for `.npz` archives (supports Stored=0 and Deflate=8 via EOCD + Central Directory).
pub fn read_npz_arrays(path: &Path) -> Result<HashMap<String, Vec<f32>>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() < 22 {
        return Err("zip file too small".into());
    }

    // Locate End of Central Directory (PK\x05\x06) scanning backward
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for i in (search_start..=bytes.len() - 22).rev() {
        if &bytes[i..i + 4] == b"PK\x05\x06" {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "ZIP EOCD signature not found".to_string())?;
    let entries = u16::from_le_bytes([bytes[eocd + 10], bytes[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        bytes[eocd + 16],
        bytes[eocd + 17],
        bytes[eocd + 18],
        bytes[eocd + 19],
    ]) as usize;

    let mut out = HashMap::new();
    let mut cur = cd_offset;
    for _ in 0..entries {
        if cur + 46 > bytes.len() || &bytes[cur..cur + 4] != b"PK\x01\x02" {
            return Err("invalid ZIP central directory entry".into());
        }
        let method = u16::from_le_bytes([bytes[cur + 10], bytes[cur + 11]]);
        let comp_size = u32::from_le_bytes([
            bytes[cur + 20],
            bytes[cur + 21],
            bytes[cur + 22],
            bytes[cur + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([bytes[cur + 28], bytes[cur + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[cur + 30], bytes[cur + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[cur + 32], bytes[cur + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            bytes[cur + 42],
            bytes[cur + 43],
            bytes[cur + 44],
            bytes[cur + 45],
        ]) as usize;

        let name = std::str::from_utf8(&bytes[cur + 46..cur + 46 + name_len])
            .unwrap_or("")
            .to_string();
        cur += 46 + name_len + extra_len + comment_len;

        if local_off + 30 > bytes.len() || &bytes[local_off..local_off + 4] != b"PK\x03\x04" {
            return Err("invalid ZIP local file header".into());
        }
        let l_name_len = u16::from_le_bytes([bytes[local_off + 26], bytes[local_off + 27]]) as usize;
        let l_extra_len = u16::from_le_bytes([bytes[local_off + 28], bytes[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        if data_start + comp_size > bytes.len() {
            return Err("truncated ZIP entry data".into());
        }
        let comp_slice = &bytes[data_start..data_start + comp_size];
        let raw_npy = match method {
            0 => comp_slice.to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(comp_slice);
                let mut buf = Vec::new();
                dec.read_to_end(&mut buf)
                    .map_err(|e| format!("deflate decode failed for {name}: {e}"))?;
                buf
            }
            other => return Err(format!("unsupported ZIP compression method {other}")),
        };
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        if let Ok(arr) = parse_npy_f32(&raw_npy) {
            out.insert(key, arr);
        }
    }
    Ok(out)
}

pub fn default_trajectories_dir() -> PathBuf {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".yu-control").join("trajectories")
}

/// Load real `(z_pre, action, z_post)` desktop transitions from a `TrajectoryStore` directory.
pub fn load_real_trajectories(
    traj_dir: &Path,
    embed_dim: usize,
    frame_w: f32,
    frame_h: f32,
    filter_non_gui: bool,
) -> (Vec<TransitionSample>, usize) {
    load_real_trajectories_with_space(traj_dir, embed_dim, frame_w, frame_h, filter_non_gui, false)
}

/// Load real desktop transitions using either global CLS (`use_patch = false`)
/// or localized 3x3 click-patch vectors (`use_patch = true`, G2 cross-layout generalization).
pub fn load_real_trajectories_with_space(
    traj_dir: &Path,
    embed_dim: usize,
    frame_w: f32,
    frame_h: f32,
    filter_non_gui: bool,
    use_patch: bool,
) -> (Vec<TransitionSample>, usize) {
    let events_path = traj_dir.join("events.jsonl");
    let vec_dir = traj_dir.join("vectors");
    let Ok(content) = fs::read_to_string(&events_path) else {
        return (Vec::new(), 0);
    };

    let (k_pre, k_post) = if use_patch {
        ("z_patch_pre", "z_patch_post")
    } else {
        ("z_pre", "z_post")
    };

    let mut samples = Vec::new();
    let mut skipped_non_gui = 0usize;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(meta) = serde_json::from_str::<TrajectoryMeta>(trimmed) else {
            continue;
        };
        if !meta.ok {
            continue;
        }
        if filter_non_gui && is_non_gui_action(&meta.action) {
            skipped_non_gui += 1;
            continue;
        }
        let npz_path = vec_dir.join(&meta.vec_file);
        if !npz_path.is_file() {
            continue;
        }
        let Ok(mut arrays) = read_npz_arrays(&npz_path) else {
            continue;
        };
        let (Some(mut z_pre), Some(mut z_post)) = (arrays.remove(k_pre), arrays.remove(k_post))
        else {
            continue;
        };
        if z_pre.len() != embed_dim || z_post.len() != embed_dim {
            continue;
        }
        l2_normalize_slice(&mut z_pre);
        l2_normalize_slice(&mut z_post);
        let action_vec = encode_action_vec(&meta.action, frame_w, frame_h);
        samples.push(TransitionSample {
            z_pre,
            z_post,
            action: meta.action,
            action_vec,
            is_real: true,
        });
    }
    (samples, skipped_non_gui)
}

/// Optional structured desktop-transition augmentation when real sample count is below `min_samples`.
pub fn augment_dataset_if_needed(
    real: Vec<TransitionSample>,
    min_samples: usize,
    embed_dim: usize,
    seed: u64,
) -> Vec<TransitionSample> {
    let mut out = real;
    if out.len() >= min_samples {
        return out;
    }
    let mut rng = SeededRng::new(seed);
    let families = [
        ("click", 0.22f32),
        ("double_click", 0.28f32),
        ("right_click", 0.24f32),
        ("type", 0.16f32),
        ("hotkey", 0.14f32),
        ("scroll", 0.30f32),
        ("click_element", 0.20f32),
        ("open_app", 0.45f32),
    ];
    let mut bases: Vec<Vec<f32>> = Vec::with_capacity(families.len());
    for _ in 0..families.len() {
        let mut v: Vec<f32> = (0..embed_dim).map(|_| rng.next_normal()).collect();
        l2_normalize_slice(&mut v);
        bases.push(v);
    }

    let need = min_samples - out.len();
    for i in 0..need {
        let f_idx = i % families.len();
        let (fam, mag) = families[f_idx];
        let action = match fam {
            "click" => format!("click {} {}", 160 + (i * 97) % 960, 120 + (i * 61) % 520),
            "double_click" => format!(
                "double_click {} {}",
                220 + (i * 83) % 880,
                160 + (i * 53) % 480
            ),
            "right_click" => format!(
                "right_click {} {}",
                200 + (i * 71) % 840,
                180 + (i * 47) % 420
            ),
            "type" => format!("type \"desktop sample {i}\""),
            "hotkey" => {
                if i % 2 == 0 {
                    "hotkey ctrl+s".into()
                } else {
                    "hotkey ctrl+c".into()
                }
            }
            "scroll" => {
                if i % 2 == 0 {
                    "scroll 640 360 0 -300".into()
                } else {
                    "scroll 640 360 0 300".into()
                }
            }
            "click_element" => format!("click_element {}", (i % 16) + 1),
            _ => {
                if i % 2 == 0 {
                    "open_app \"Notepad\"".into()
                } else {
                    "open_app \"Calculator\"".into()
                }
            }
        };

        let mut z_pre: Vec<f32> = (0..embed_dim).map(|_| rng.next_normal()).collect();
        l2_normalize_slice(&mut z_pre);
        let mut z_post: Vec<f32> = z_pre
            .iter()
            .zip(&bases[f_idx])
            .map(|(&p, &b)| p + mag * b + rng.next_normal() * 0.025)
            .collect();
        l2_normalize_slice(&mut z_post);
        let action_vec = encode_action_vec(&action, 1280.0, 720.0);
        out.push(TransitionSample {
            z_pre,
            z_post,
            action,
            action_vec,
            is_real: false,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_handles_common_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xBC00) + 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn parse_npy_f32_reads_synthetic_v1_buffer() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"\x93NUMPY\x01\x00");
        let hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (3,), }       \n";
        buf.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        buf.extend_from_slice(hdr.as_bytes());
        for v in [1.25f32, -0.5, 3.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let parsed = parse_npy_f32(&buf).expect("valid npy");
        assert_eq!(parsed, vec![1.25, -0.5, 3.0]);
    }
}
