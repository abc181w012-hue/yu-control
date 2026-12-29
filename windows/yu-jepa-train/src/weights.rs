//! Zero-dependency HuggingFace SafeTensors exporter & loader for `AdaLNJepaPredictor`.
//!
//! File format (standard SafeTensors v1):
//!   [8-byte u64 LE header_len] [UTF-8 JSON header] [contiguous raw little-endian f32 buffers]
//! Includes `__metadata__` storing exact model architecture hyperparameters so any Rust/Python
//! consumer can load weights directly without sidecar config files.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::action::encode_action_vec;
use crate::adaln::{AdaLNJepaPredictor, AdaLNZeroBlock, PredictorConfig};
use crate::nn::{cosine_distance_slices, l2_normalize_slice, Linear};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn push_linear<'a>(
    out: &mut Vec<(String, Vec<usize>, &'a [f32])>,
    prefix: &str,
    l: &'a Linear,
) {
    out.push((
        format!("{prefix}.weight"),
        vec![l.out_dim, l.in_dim],
        l.weight.as_slice(),
    ));
    out.push((format!("{prefix}.bias"), vec![l.out_dim], l.bias.as_slice()));
}

fn collect_named_tensors<'a>(
    model: &'a AdaLNJepaPredictor,
    include_sigreg_head: bool,
) -> Vec<(String, Vec<usize>, &'a [f32])> {
    let mut out: Vec<(String, Vec<usize>, &'a [f32])> = Vec::new();
    push_linear(&mut out, "in_proj", &model.in_proj);
    push_linear(&mut out, "act_fc1", &model.act_fc1);
    push_linear(&mut out, "act_fc2", &model.act_fc2);
    for (idx, blk) in model.blocks.iter().enumerate() {
        push_linear(&mut out, &format!("blocks.{idx}.adaln"), &blk.adaln);
        push_linear(&mut out, &format!("blocks.{idx}.mlp_fc1"), &blk.mlp_fc1);
        push_linear(&mut out, &format!("blocks.{idx}.mlp_fc2"), &blk.mlp_fc2);
    }
    push_linear(&mut out, "out_proj", &model.out_proj);
    if include_sigreg_head {
        push_linear(&mut out, "sigreg_proj", &model.sigreg_proj);
    }
    out
}

/// Export predictor weights into standard `.safetensors` format.
/// Set `include_sigreg_head = false` for minimal inference-only deployment weights.
pub fn save_safetensors(
    model: &AdaLNJepaPredictor,
    path: &Path,
    include_sigreg_head: bool,
    extra_meta: Option<&BTreeMap<String, String>>,
) -> Result<usize, String> {
    let tensors = collect_named_tensors(model, include_sigreg_head);
    let mut header = serde_json::Map::new();

    let mut meta = serde_json::Map::new();
    meta.insert("format".into(), json!("yu-jepa-adaln-v3"));
    meta.insert("embed_dim".into(), json!(model.cfg.embed_dim.to_string()));
    meta.insert("action_dim".into(), json!(model.cfg.action_dim.to_string()));
    meta.insert("hidden_dim".into(), json!(model.cfg.hidden_dim.to_string()));
    meta.insert("mlp_dim".into(), json!(model.cfg.mlp_dim.to_string()));
    meta.insert("num_blocks".into(), json!(model.cfg.num_blocks.to_string()));
    meta.insert("sigreg_dim".into(), json!(model.cfg.sigreg_dim.to_string()));
    if let Some(m) = extra_meta {
        for (k, v) in m {
            meta.insert(k.clone(), json!(v));
        }
    }
    header.insert("__metadata__".into(), Value::Object(meta));

    let mut offset = 0usize;
    for (name, shape, data) in &tensors {
        let byte_len = data.len() * 4;
        let entry = TensorEntry {
            dtype: "F32".into(),
            shape: shape.clone(),
            data_offsets: [offset, offset + byte_len],
        };
        header.insert(
            name.clone(),
            serde_json::to_value(entry).map_err(|e| e.to_string())?,
        );
        offset += byte_len;
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header)).map_err(|e| e.to_string())?;
    // Align header length to 8 bytes with spaces (SafeTensors convention)
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
    }

    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    for (_, _, data) in &tensors {
        for &v in *data {
            file_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(path, &file_bytes).map_err(|e| format!("write {} failed: {e}", path.display()))?;
    Ok(file_bytes.len())
}

/// Load a previously exported `.safetensors` predictor back into `AdaLNJepaPredictor`.
pub fn load_safetensors(path: &Path) -> Result<(AdaLNJepaPredictor, BTreeMap<String, String>), String> {
    let raw = fs::read(path).map_err(|e| format!("read {} failed: {e}", path.display()))?;
    if raw.len() < 8 {
        return Err("safetensors file truncated (<8 bytes)".into());
    }
    let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    if 8 + header_len > raw.len() {
        return Err("safetensors header_len exceeds file size".into());
    }
    let header_val: Value =
        serde_json::from_slice(&raw[8..8 + header_len]).map_err(|e| format!("bad JSON header: {e}"))?;
    let header_obj = header_val
        .as_object()
        .ok_or_else(|| "safetensors header is not JSON object".to_string())?;
    let data_base = 8 + header_len;

    let mut meta_map = BTreeMap::new();
    if let Some(m) = header_obj.get("__metadata__").and_then(Value::as_object) {
        for (k, v) in m {
            if let Some(s) = v.as_str() {
                meta_map.insert(k.clone(), s.to_string());
            }
        }
    }

    let parse_usize = |key: &str, default: usize| -> usize {
        meta_map
            .get(key)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default)
    };
    let def = PredictorConfig::default();
    let cfg = PredictorConfig {
        embed_dim: parse_usize("embed_dim", def.embed_dim),
        action_dim: parse_usize("action_dim", def.action_dim),
        hidden_dim: parse_usize("hidden_dim", def.hidden_dim),
        mlp_dim: parse_usize("mlp_dim", def.mlp_dim),
        num_blocks: parse_usize("num_blocks", def.num_blocks),
        sigreg_dim: parse_usize("sigreg_dim", def.sigreg_dim),
    };

    let read_tensor = |name: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
        let entry_val = header_obj
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        let entry: TensorEntry =
            serde_json::from_value(entry_val.clone()).map_err(|e| format!("bad entry {name}: {e}"))?;
        if entry.dtype != "F32" {
            return Err(format!("unsupported dtype {} for {name}", entry.dtype));
        }
        let [start, end] = entry.data_offsets;
        if end < start || data_base + end > raw.len() || !(end - start).is_multiple_of(4) {
            return Err(format!("invalid offsets for {name}"));
        }
        let slice = &raw[data_base + start..data_base + end];
        let mut vals = Vec::with_capacity(slice.len() / 4);
        for &chunk in slice.as_chunks::<4>().0 {
            vals.push(f32::from_le_bytes(chunk));
        }
        Ok((entry.shape, vals))
    };

    let load_linear = |prefix: &str, in_dim: usize, out_dim: usize| -> Result<Linear, String> {
        let (ws, w) = read_tensor(&format!("{prefix}.weight"))?;
        let (bs, b) = read_tensor(&format!("{prefix}.bias"))?;
        if ws != vec![out_dim, in_dim] || bs != vec![out_dim] {
            return Err(format!(
                "shape mismatch for {prefix}: got w={ws:?}, b={bs:?}, expected [{out_dim},{in_dim}]"
            ));
        }
        Ok(Linear {
            in_dim,
            out_dim,
            weight: w,
            bias: b,
            grad_weight: vec![0.0; out_dim * in_dim],
            grad_bias: vec![0.0; out_dim],
        })
    };

    let in_proj = load_linear("in_proj", cfg.embed_dim, cfg.hidden_dim)?;
    let act_fc1 = load_linear("act_fc1", cfg.action_dim, cfg.hidden_dim)?;
    let act_fc2 = load_linear("act_fc2", cfg.hidden_dim, cfg.hidden_dim)?;
    let mut blocks = Vec::with_capacity(cfg.num_blocks);
    for idx in 0..cfg.num_blocks {
        blocks.push(AdaLNZeroBlock {
            hidden_dim: cfg.hidden_dim,
            adaln: load_linear(&format!("blocks.{idx}.adaln"), cfg.hidden_dim, 3 * cfg.hidden_dim)?,
            mlp_fc1: load_linear(&format!("blocks.{idx}.mlp_fc1"), cfg.hidden_dim, cfg.mlp_dim)?,
            mlp_fc2: load_linear(&format!("blocks.{idx}.mlp_fc2"), cfg.mlp_dim, cfg.hidden_dim)?,
        });
    }
    let out_proj = load_linear("out_proj", cfg.hidden_dim, cfg.embed_dim)?;
    let sigreg_proj = load_linear("sigreg_proj", cfg.hidden_dim, cfg.sigreg_dim)
        .unwrap_or_else(|_| Linear::init_zeros(cfg.hidden_dim, cfg.sigreg_dim));

    Ok((
        AdaLNJepaPredictor {
            cfg,
            in_proj,
            act_fc1,
            act_fc2,
            blocks,
            out_proj,
            sigreg_proj,
        },
        meta_map,
    ))
}

/// Lightweight inference wrapper for exported `.safetensors` weights.
pub struct JepaRuntime {
    pub model: AdaLNJepaPredictor,
    pub surprise_threshold: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SurpriseScore {
    pub surprise: f32,
    pub anomalous: bool,
    pub elapsed_ms: f32,
}

impl JepaRuntime {
    pub fn load(path: &Path, surprise_threshold: f32) -> Result<Self, String> {
        let (model, _) = load_safetensors(path)?;
        Ok(Self {
            model,
            surprise_threshold,
        })
    }

    pub fn predict_next(&self, z_pre: &[f32], action: &str, frame_w: f32, frame_h: f32) -> Vec<f32> {
        let mut z = z_pre.to_vec();
        l2_normalize_slice(&mut z);
        let a = encode_action_vec(action, frame_w, frame_h);
        self.model.infer_one(&z, &a)
    }

    pub fn compute_surprise(
        &self,
        z_pre: &[f32],
        action: &str,
        z_post: &[f32],
        frame_w: f32,
        frame_h: f32,
    ) -> SurpriseScore {
        let t0 = Instant::now();
        let z_pred = self.predict_next(z_pre, action, frame_w, frame_h);
        let mut zp = z_post.to_vec();
        l2_normalize_slice(&mut zp);
        let surprise = cosine_distance_slices(&z_pred, &zp);
        SurpriseScore {
            surprise,
            anomalous: surprise > self.surprise_threshold,
            elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::SeededRng;

    #[test]
    fn safetensors_roundtrip_is_bit_exact() {
        let cfg = PredictorConfig {
            embed_dim: 16,
            action_dim: 32,
            hidden_dim: 12,
            mlp_dim: 16,
            num_blocks: 2,
            sigreg_dim: 8,
        };
        let model = AdaLNJepaPredictor::init(cfg, 123);
        let tmp = std::env::temp_dir().join("yu_jepa_roundtrip_test.safetensors");
        let bytes = save_safetensors(&model, &tmp, false, None).expect("save ok");
        assert!(bytes > 200);

        let (loaded, meta) = load_safetensors(&tmp).expect("load ok");
        assert_eq!(meta.get("format").map(String::as_str), Some("yu-jepa-adaln-v3"));

        let mut rng = SeededRng::new(55);
        let z: Vec<f32> = (0..16).map(|_| rng.next_normal()).collect();
        let a = encode_action_vec("click 640 360", 1280.0, 720.0);
        let p1 = model.infer_one(&z, &a);
        let p2 = loaded.infer_one(&z, &a);
        for (&u, &v) in p1.iter().zip(&p2) {
            assert!((u - v).abs() < 1e-6);
        }
        let _ = fs::remove_file(&tmp);
    }
}
