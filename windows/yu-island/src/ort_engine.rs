use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

pub fn models_dir() -> PathBuf {
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".yu-control").join("models")
}

pub fn locate_ort_dylib() -> Option<PathBuf> {
    if let Ok(p) = env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p.trim());
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("onnxruntime.dll");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    let candidates = [
        PathBuf::from(r"D:\12286\Documents\freefall-windows\.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"),
        PathBuf::from(".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
        PathBuf::from("../.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
        PathBuf::from("../../.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    None
}

pub fn ensure_ort_env() -> Result<&'static Environment, String> {
    let res = ORT_ENV.get_or_init(|| {
        let dll = locate_ort_dylib().ok_or_else(|| {
            "onnxruntime.dll not found (set ORT_DYLIB_PATH or place next to exe)".to_string()
        })?;
        ort::init_from(dll)
            .map_err(|e| format!("ort::init_from failed: {e}"))?
            .build()
            .map_err(|e| format!("ort::EnvironmentBuilder::build failed: {e}"))
    });
    res.as_ref().map_err(|e| e.clone())
}

fn l2_normalize(slice: &mut [f32]) {
    let norm = slice.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
    for v in slice.iter_mut() {
        *v /= norm;
    }
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 1.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    (1.0 - dot).clamp(0.0, 2.0)
}

#[derive(Debug, Clone)]
pub struct Dinov2Embedding {
    pub cls: Vec<f32>,
    pub patch_side: usize,
    pub patch_dim: usize,
    pub patches: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct RustLatentDelta {
    pub global_distance: f32,
    pub local_distance: Option<f32>,
    pub effective_distance: f32,
    pub meaningful_change: bool,
    pub elapsed_ms: f32,
}

pub struct RustDinov2Verifier {
    model_path: PathBuf,
    idle_unload: Duration,
    change_threshold: f32,
    session: Option<Session>,
    last_used: Option<Instant>,
}

impl RustDinov2Verifier {
    pub fn new(model_path: Option<PathBuf>, idle_unload_secs: u64, change_threshold: f32) -> Self {
        let resolved = model_path
            .or_else(|| env::var("YU_DINOV2_ONNX").ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from))
            .unwrap_or_else(|| models_dir().join("dinov2_small.onnx"));
        Self {
            model_path: resolved,
            idle_unload: Duration::from_secs(idle_unload_secs.max(5)),
            change_threshold: change_threshold.max(0.005),
            session: None,
            last_used: None,
        }
    }

    pub fn is_model_present(&self) -> bool {
        self.model_path.is_file()
    }

    pub fn unload(&mut self) {
        self.session = None;
        self.last_used = None;
    }

    pub fn maybe_unload_if_idle(&mut self) -> bool {
        if let (Some(_), Some(ts)) = (&self.session, self.last_used) {
            if ts.elapsed() >= self.idle_unload {
                self.unload();
                return true;
            }
        }
        false
    }

    fn ensure_session(&mut self) -> Result<&mut Session, String> {
        if self.session.is_none() {
            if !self.model_path.is_file() {
                return Err(format!("DINOv2 ONNX not found: {}", self.model_path.display()));
            }
            let env = ensure_ort_env()?;
            let sess = Session::builder(env)
                .map_err(|e| format!("Session::builder failed: {e}"))?
                .with_intra_threads(4)
                .map_err(|e| format!("with_intra_threads failed: {e}"))?
                .commit_from_file(&self.model_path)
                .map_err(|e| format!("commit_from_file failed: {e}"))?;
            self.session = Some(sess);
        }
        self.last_used = Some(Instant::now());
        Ok(self.session.as_mut().unwrap())
    }

    pub fn encode_jpeg(&mut self, jpeg_bytes: &[u8]) -> Result<Dinov2Embedding, String> {
        self.maybe_unload_if_idle();
        let dyn_img = image::load_from_memory(jpeg_bytes)
            .map_err(|e| format!("JPEG decode failed: {e}"))?;
        let rgb = dyn_img
            .resize_exact(224, 224, image::imageops::FilterType::Triangle)
            .to_rgb8();

        let plane = 224 * 224;
        let mut nchw = vec![0.0f32; 3 * plane];
        for (idx, px) in rgb.pixels().enumerate() {
            nchw[idx] = (px[0] as f32 / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
            nchw[plane + idx] = (px[1] as f32 / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
            nchw[2 * plane + idx] = (px[2] as f32 / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
        }

        let input_tensor = Tensor::from_array(([1usize, 3, 224, 224], nchw))
            .map_err(|e| format!("Tensor::from_array failed: {e}"))?;
        let sess = self.ensure_session()?;
        let outputs = sess
            .run(ort::inputs![input_tensor])
            .map_err(|e| format!("DINOv2 run failed: {e}"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract tensor failed: {e}"))?;

        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        if dims.len() == 3 && dims[1] >= 2 {
            let seq_len = dims[1];
            let dim = dims[2];
            let mut cls = data[..dim].to_vec();
            l2_normalize(&mut cls);

            let num_patches = seq_len - 1;
            let side = (num_patches as f64).sqrt().round() as usize;
            let mut patches = if side * side == num_patches {
                data[dim..dim + num_patches * dim].to_vec()
            } else {
                Vec::new()
            };
            if !patches.is_empty() {
                for chunk in patches.chunks_exact_mut(dim) {
                    l2_normalize(chunk);
                }
            }
            Ok(Dinov2Embedding {
                cls,
                patch_side: if patches.is_empty() { 0 } else { side },
                patch_dim: dim,
                patches,
            })
        } else {
            let mut cls = data.to_vec();
            l2_normalize(&mut cls);
            Ok(Dinov2Embedding {
                cls,
                patch_side: 0,
                patch_dim: data.len(),
                patches: Vec::new(),
            })
        }
    }

    pub fn compare_frames(
        &mut self,
        pre_jpg: &[u8],
        post_jpg: &[u8],
        focus_norm_xy: Option<(f32, f32)>,
    ) -> Result<RustLatentDelta, String> {
        let t0 = Instant::now();
        if pre_jpg == post_jpg {
            return Ok(RustLatentDelta {
                global_distance: 0.0,
                local_distance: focus_norm_xy.map(|_| 0.0),
                effective_distance: 0.0,
                meaningful_change: false,
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
            });
        }
        let e1 = self.encode_jpeg(pre_jpg)?;
        let e2 = self.encode_jpeg(post_jpg)?;
        let g_dist = cosine_distance(&e1.cls, &e2.cls);

        let mut l_dist = None;
        if let Some((nx, ny)) = focus_norm_xy {
            if e1.patch_side > 0 && e1.patch_side == e2.patch_side && e1.patch_dim == e2.patch_dim {
                let side = e1.patch_side;
                let dim = e1.patch_dim;
                let cx = ((nx.clamp(0.0, 0.999)) * side as f32) as usize;
                let cy = ((ny.clamp(0.0, 0.999)) * side as f32) as usize;
                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 2).min(side);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 2).min(side);
                let mut sum_dist = 0.0f32;
                let mut count = 0usize;
                for py in y0..y1 {
                    for px in x0..x1 {
                        let off = (py * side + px) * dim;
                        sum_dist += cosine_distance(&e1.patches[off..off + dim], &e2.patches[off..off + dim]);
                        count += 1;
                    }
                }
                if count > 0 {
                    l_dist = Some(sum_dist / count as f32);
                }
            }
        }

        let eff = l_dist.map_or(g_dist, |l| g_dist.max(l));
        Ok(RustLatentDelta {
            global_distance: g_dist,
            local_distance: l_dist,
            effective_distance: eff,
            meaningful_change: eff >= self.change_threshold,
            elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        })
    }
}

pub struct RustSileroVad {
    session: Option<Session>,
    state: Vec<f32>,
    threshold: f32,
}

impl RustSileroVad {
    pub fn new(model_path: Option<PathBuf>, threshold: f32) -> Self {
        let resolved = model_path.unwrap_or_else(|| models_dir().join("silero_vad.onnx"));
        let session = if resolved.is_file() {
            ensure_ort_env()
                .ok()
                .and_then(|env| Session::builder(env).ok())
                .and_then(|b| b.with_intra_threads(1).ok())
                .and_then(|mut b| b.commit_from_file(&resolved).ok())
        } else {
            None
        };
        Self {
            session,
            state: vec![0.0f32; 2 * 1 * 128],
            threshold: threshold.clamp(0.1, 0.95),
        }
    }

    pub fn reset(&mut self) {
        self.state.fill(0.0);
    }

    /// Evaluate a 16kHz PCM16 chunk (512 samples for Silero ONNX; energy fallback if model absent).
    pub fn speech_probability(&mut self, pcm16: &[i16]) -> f32 {
        if pcm16.is_empty() {
            return 0.0;
        }
        if let Some(sess) = self.session.as_mut() {
            let mut input_f32 = vec![0.0f32; 512];
            for (i, &s) in pcm16.iter().take(512).enumerate() {
                input_f32[i] = (s as f32) / 32768.0;
            }
            if let (Ok(t_in), Ok(t_state), Ok(t_sr)) = (
                Tensor::from_array(([1usize, 512], input_f32)),
                Tensor::from_array(([2usize, 1, 128], self.state.clone())),
                Tensor::from_array(([1usize], vec![16000i64])),
            ) {
                if let Ok(outputs) = sess.run(ort::inputs![
                    "input" => t_in,
                    "state" => t_state,
                    "sr" => t_sr
                ]) {
                    if let Ok((_, next_state)) = outputs[1].try_extract_tensor::<f32>() {
                        if next_state.len() == self.state.len() {
                            self.state.copy_from_slice(next_state);
                        }
                    }
                    if let Ok((_, prob)) = outputs[0].try_extract_tensor::<f32>() {
                        if let Some(&p) = prob.first() {
                            return p.clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        // Energy RMS fallback when silero_vad.onnx is not installed yet
        let rms = (pcm16.iter().map(|&s| {
            let f = s as f32 / 32768.0;
            f * f
        }).sum::<f32>()
            / pcm16.len() as f32)
            .sqrt();
        (rms * 14.0).clamp(0.0, 1.0)
    }

    pub fn is_speech(&mut self, pcm16: &[i16]) -> bool {
        self.speech_probability(pcm16) >= self.threshold
    }
}

pub struct RustSenseVoiceAsr {
    session: Option<Session>,
    tokens: HashMap<usize, String>,
}

impl RustSenseVoiceAsr {
    pub fn new(model_path: Option<PathBuf>, tokens_path: Option<PathBuf>) -> Self {
        let mp = model_path.unwrap_or_else(|| models_dir().join("sensevoice_int8.onnx"));
        let tp = tokens_path.unwrap_or_else(|| models_dir().join("sensevoice_tokens.txt"));
        let tokens = load_token_table(&tp);
        let session = if mp.is_file() && !tokens.is_empty() {
            ensure_ort_env()
                .ok()
                .and_then(|env| Session::builder(env).ok())
                .and_then(|b| b.with_intra_threads(4).ok())
                .and_then(|mut b| b.commit_from_file(&mp).ok())
        } else {
            None
        };
        Self { session, tokens }
    }

    pub fn is_ready(&self) -> bool {
        self.session.is_some()
    }

    pub fn decode_ctc_ids(&self, ids: &[usize]) -> String {
        ctc_greedy_decode(ids, &self.tokens)
    }
}

fn load_token_table(path: &Path) -> HashMap<usize, String> {
    let mut map = HashMap::new();
    let Ok(raw) = fs::read_to_string(path) else {
        return map;
    };
    for (line_idx, line) in raw.lines().enumerate() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 2 {
            if let Ok(id) = parts[1].parse::<usize>() {
                map.insert(id, parts[0].to_string());
                continue;
            }
        }
        if !line.trim().is_empty() {
            map.insert(line_idx, line.trim().to_string());
        }
    }
    map
}

pub fn ctc_greedy_decode(ids: &[usize], tokens: &HashMap<usize, String>) -> String {
    let mut out = String::new();
    let mut prev = 0usize;
    for &id in ids {
        if id != 0 && id != prev {
            if let Some(tok) = tokens.get(&id) {
                if !tok.starts_with("<|") {
                    out.push_str(&tok.replace('▁', " "));
                }
            }
        }
        prev = id;
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::{ctc_greedy_decode, RustDinov2Verifier, RustSileroVad};
    use image::{codecs::jpeg::JpegEncoder, ColorType, RgbImage};
    use std::collections::HashMap;
    use std::io::Cursor;

    fn synth_jpeg(bg: [u8; 3], rect: Option<(u32, u32, u32, u32, [u8; 3])>) -> Vec<u8> {
        let mut img = RgbImage::from_fn(256, 256, |_, _| image::Rgb(bg));
        if let Some((x0, y0, x1, y1, col)) = rect {
            for y in y0..y1.min(256) {
                for x in x0..x1.min(256) {
                    img.put_pixel(x, y, image::Rgb(col));
                }
            }
        }
        let mut out = Vec::new();
        let mut cur = Cursor::new(&mut out);
        JpegEncoder::new_with_quality(&mut cur, 85)
            .encode(img.as_raw(), 256, 256, ColorType::Rgb8.into())
            .unwrap();
        out
    }

    #[test]
    fn ort_dinov2_real_inference_detects_local_button_change() {
        let mut verifier = RustDinov2Verifier::new(None, 60, 0.05);
        if !verifier.is_model_present() {
            return;
        }
        let img_a = synth_jpeg([28, 32, 40], None);
        let img_b = synth_jpeg([28, 32, 40], Some((190, 190, 232, 232, [240, 90, 60])));

        let d_far = verifier.compare_frames(&img_a, &img_b, Some((0.1, 0.1))).unwrap();
        let d_hit = verifier.compare_frames(&img_a, &img_b, Some((0.82, 0.82))).unwrap();
        assert!(d_hit.meaningful_change);
        assert!(d_hit.local_distance.unwrap() > d_far.local_distance.unwrap());
        verifier.unload();
    }

    #[test]
    fn silero_vad_energy_fallback_detects_speech_vs_silence() {
        let mut vad = RustSileroVad::new(Some(std::path::PathBuf::from("nonexistent_vad.onnx")), 0.4);
        let silence = vec![0i16; 512];
        let loud = vec![12000i16; 512];
        assert!(!vad.is_speech(&silence));
        assert!(vad.is_speech(&loud));
    }

    #[test]
    fn ctc_greedy_decode_collapses_blanks_and_repeats() {
        let mut table = HashMap::new();
        table.insert(1, "<|zh|>".into());
        table.insert(2, "打".into());
        table.insert(3, "开".into());
        assert_eq!(ctc_greedy_decode(&[0, 1, 2, 2, 0, 3, 3, 0], &table), "打开");
    }
}
