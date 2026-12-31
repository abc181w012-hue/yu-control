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

pub fn model_search_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![models_dir()];
    if let Ok(local) = env::var("LOCALAPPDATA") {
        let trimmed = local.trim();
        if !trimmed.is_empty() {
            dirs.push(PathBuf::from(trimmed).join("MiniSkydive").join("models"));
        }
    }
    dirs
}

pub fn resolve_silero_vad_path() -> Option<PathBuf> {
    for dir in model_search_dirs() {
        let p = dir.join("silero_vad.onnx");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn resolve_sensevoice_model_paths() -> Option<(PathBuf, PathBuf)> {
    let pairs = [
        ("sensevoice_int8.onnx", "sensevoice_tokens.txt"),
        ("sensevoice/model.int8.onnx", "sensevoice/tokens.txt"),
        ("sensevoice/model.onnx", "sensevoice/tokens.txt"),
    ];
    for dir in model_search_dirs() {
        for (m_rel, t_rel) in pairs {
            let mp = dir.join(m_rel);
            let tp = dir.join(t_rel);
            if mp.is_file() && tp.is_file() {
                return Some((mp, tp));
            }
        }
    }
    None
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
    candidates.into_iter().find(|c| c.is_file())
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

#[allow(dead_code)]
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
    context: [f32; 64],
    threshold: f32,
}

impl RustSileroVad {
    pub fn new(model_path: Option<PathBuf>, threshold: f32) -> Self {
        let resolved = model_path
            .or_else(resolve_silero_vad_path)
            .unwrap_or_else(|| models_dir().join("silero_vad.onnx"));
        let session = if resolved.is_file() {
            match ensure_ort_env()
                .and_then(|env| Session::builder(env).map_err(|e| format!("builder: {e}")))
                .and_then(|b| b.with_intra_threads(1).map_err(|e| format!("threads: {e}")))
                .and_then(|mut b| b.commit_from_file(&resolved).map_err(|e| format!("load vad: {e}")))
            {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("[RustSileroVad] init failed for {}: {e}", resolved.display());
                    None
                }
            }
        } else {
            None
        };
        Self {
            session,
            state: vec![0.0f32; 2 * 128],
            context: [0.0f32; 64],
            threshold: threshold.clamp(0.1, 0.95),
        }
    }

    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }

    /// Evaluate a 16kHz PCM16 chunk (512 samples + 64-sample Silero v5 context = 576 samples).
    pub fn speech_probability(&mut self, pcm16: &[i16]) -> f32 {
        if pcm16.is_empty() {
            return 0.0;
        }
        if let Some(sess) = self.session.as_mut() {
            let mut input_f32 = vec![0.0f32; 64 + 512];
            input_f32[..64].copy_from_slice(&self.context);
            for (i, &s) in pcm16.iter().take(512).enumerate() {
                input_f32[64 + i] = (s as f32) / 32768.0;
            }
            self.context.copy_from_slice(&input_f32[512..576]);
            if let (Ok(t_in), Ok(t_state), Ok(t_sr)) = (
                Tensor::from_array(([1usize, 576], input_f32)),
                Tensor::from_array(([2usize, 1, 128], self.state.clone())),
                Tensor::from_array(([0usize; 0], vec![16000i64])),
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

pub fn resample_pcm24k_bytes_to_16k_i16(pcm24k_le: &[u8]) -> Vec<i16> {
    let n24 = pcm24k_le.len() / 2;
    if n24 < 2 {
        return Vec::new();
    }
    let mut s24 = Vec::with_capacity(n24);
    let (chunks, _) = pcm24k_le.as_chunks::<2>();
    for ch in chunks {
        s24.push(i16::from_le_bytes(*ch) as f32);
    }
    let n16 = (n24 * 2) / 3;
    let mut out = Vec::with_capacity(n16);
    for i in 0..n16 {
        let pos = (i as f32) * 1.5;
        let idx = (pos as usize).min(n24 - 1);
        let next = (idx + 1).min(n24 - 1);
        let frac = pos - idx as f32;
        let v = s24[idx] * (1.0 - frac) + s24[next] * frac;
        out.push(v.clamp(-32768.0, 32767.0) as i16);
    }
    out
}

fn fft_512_mag_sq(frame: &[f32; 512]) -> [f32; 257] {
    let mut re = *frame;
    let mut im = [0.0f32; 512];
    let n = 512usize;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / (len as f32);
        let (wlen_re, wlen_im) = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let (mut w_re, mut w_im) = (1.0f32, 0.0f32);
            for k in 0..(len / 2) {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + len / 2] * w_re - im[i + k + len / 2] * w_im;
                let v_im = re[i + k + len / 2] * w_im + im[i + k + len / 2] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + len / 2] = u_re - v_re;
                im[i + k + len / 2] = u_im - v_im;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                let next_w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
                w_im = next_w_im;
            }
        }
        len <<= 1;
    }
    let mut mag = [0.0f32; 257];
    for k in 0..257 {
        mag[k] = re[k] * re[k] + im[k] * im[k];
    }
    mag
}

fn build_mel_filterbank_80() -> Vec<[f32; 257]> {
    let sr = 16000.0f32;
    let hz_to_mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
    let mel_to_hz = |m: f32| 700.0 * ((m / 1127.0).exp() - 1.0);
    let m_low = hz_to_mel(20.0);
    let m_high = hz_to_mel(sr * 0.5);
    let mut bins = [0.0f32; 82];
    for (i, slot) in bins.iter_mut().enumerate() {
        let m = m_low + (m_high - m_low) * (i as f32) / 81.0;
        *slot = mel_to_hz(m) * 512.0 / sr;
    }
    let mut fb = vec![[0.0f32; 257]; 80];
    for (m, row) in fb.iter_mut().enumerate() {
        let left = bins[m];
        let center = bins[m + 1];
        let right = bins[m + 2];
        for (k, val) in row.iter_mut().enumerate() {
            let kf = k as f32;
            if kf > left && kf < center {
                *val = (kf - left) / (center - left).max(1e-6);
            } else if kf >= center && kf < right {
                *val = (right - kf) / (right - center).max(1e-6);
            }
        }
    }
    fb
}

fn compute_fbank_80(pcm16: &[i16], mel_fb: &[[f32; 257]]) -> Vec<[f32; 80]> {
    let win_len = 400usize;
    let hop = 160usize;
    if pcm16.len() < win_len {
        return Vec::new();
    }
    let n_frames = 1 + (pcm16.len() - win_len) / hop;
    let mut hamming = [0.0f32; 400];
    for (i, w) in hamming.iter_mut().enumerate() {
        *w = 0.54 - 0.46 * (2.0 * std::f32::consts::PI * (i as f32) / ((win_len - 1) as f32)).cos();
    }
    let mut feats = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let start = f * hop;
        let mut buf = [0.0f32; 512];
        let mut mean = 0.0f32;
        for i in 0..win_len {
            mean += pcm16[start + i] as f32;
        }
        mean /= win_len as f32;
        let mut prev = 0.0f32;
        for i in 0..win_len {
            let cur = pcm16[start + i] as f32 - mean;
            let pre = if i == 0 { cur - 0.97 * cur } else { cur - 0.97 * prev };
            prev = cur;
            buf[i] = pre * hamming[i];
        }
        let mag = fft_512_mag_sq(&buf);
        let mut mel_row = [0.0f32; 80];
        for m in 0..80 {
            let mut e = 0.0f32;
            for k in 0..257 {
                e += mag[k] * mel_fb[m][k];
            }
            mel_row[m] = e.max(1e-10).ln();
        }
        feats.push(mel_row);
    }
    feats
}

pub struct RustSenseVoiceAsr {
    session: Option<Session>,
    tokens: HashMap<usize, String>,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
    mel_fb: Vec<[f32; 257]>,
}

impl RustSenseVoiceAsr {
    pub fn new(model_path: Option<PathBuf>, tokens_path: Option<PathBuf>) -> Self {
        let (default_mp, default_tp) = resolve_sensevoice_model_paths().unwrap_or_else(|| {
            (
                models_dir().join("sensevoice_int8.onnx"),
                models_dir().join("sensevoice_tokens.txt"),
            )
        });
        let mp = model_path.unwrap_or(default_mp);
        let tp = tokens_path.unwrap_or(default_tp);
        let tokens = load_token_table(&tp);
        let session = if mp.is_file() && !tokens.is_empty() {
            match ensure_ort_env()
                .and_then(|env| Session::builder(env).map_err(|e| format!("builder: {e}")))
                .and_then(|b| b.with_intra_threads(4).map_err(|e| format!("threads: {e}")))
                .and_then(|mut b| b.commit_from_file(&mp).map_err(|e| format!("load asr: {e}")))
            {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("[RustSenseVoiceAsr] init failed for {}: {e}", mp.display());
                    None
                }
            }
        } else {
            eprintln!(
                "[RustSenseVoiceAsr] missing files: mp={} exists={}, tp={} tokens={}",
                mp.display(),
                mp.is_file(),
                tp.display(),
                tokens.len()
            );
            None
        };
        let mut neg_mean = vec![0.0f32; 560];
        let mut inv_stddev = vec![1.0f32; 560];
        if let Some(sess) = &session {
            if let Ok(meta) = sess.metadata() {
                if let Some(s) = meta.custom("neg_mean") {
                    let vals: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    if vals.len() == 560 {
                        neg_mean = vals;
                    }
                }
                if let Some(s) = meta.custom("inv_stddev") {
                    let vals: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    if vals.len() == 560 {
                        inv_stddev = vals;
                    }
                }
            }
        }
        Self {
            session,
            tokens,
            neg_mean,
            inv_stddev,
            mel_fb: build_mel_filterbank_80(),
        }
    }

    #[allow(dead_code)]
    pub fn is_ready(&self) -> bool {
        self.session.is_some()
    }

    pub fn transcribe_pcm16(&mut self, pcm16_16k: &[i16]) -> Result<String, String> {
        let sess = self
            .session
            .as_mut()
            .ok_or_else(|| "SenseVoice ONNX session not loaded".to_string())?;
        let frames = compute_fbank_80(pcm16_16k, &self.mel_fb);
        if frames.is_empty() {
            return Ok(String::new());
        }
        // LFR window=7, shift=6 matching sherpa-onnx SenseVoice metadata
        let lfr_m = 7usize;
        let lfr_n = 6usize;
        let pad_left = (lfr_m - 1) / 2;
        let mut padded = Vec::with_capacity(frames.len() + pad_left + lfr_m);
        for _ in 0..pad_left {
            padded.push(frames[0]);
        }
        padded.extend_from_slice(&frames);
        let t_lfr = ((padded.len().saturating_sub(lfr_m)) / lfr_n) + 1;
        let mut lfr_data = vec![0.0f32; t_lfr * 560];
        for t in 0..t_lfr {
            let base = t * lfr_n;
            for w in 0..lfr_m {
                let src_idx = (base + w).min(padded.len() - 1);
                let dst_off = t * 560 + w * 80;
                for d in 0..80 {
                    let feat_idx = w * 80 + d;
                    lfr_data[dst_off + d] =
                        (padded[src_idx][d] + self.neg_mean[feat_idx]) * self.inv_stddev[feat_idx];
                }
            }
        }

        let x_tensor = Tensor::from_array(([1usize, t_lfr, 560], lfr_data))
            .map_err(|e| format!("SenseVoice x tensor error: {e}"))?;
        let len_tensor = Tensor::from_array(([1usize], vec![t_lfr as i32]))
            .map_err(|e| format!("SenseVoice x_length error: {e}"))?;
        let lang_tensor = Tensor::from_array(([1usize], vec![0i32]))
            .map_err(|e| format!("SenseVoice language error: {e}"))?;
        let norm_tensor = Tensor::from_array(([1usize], vec![14i32]))
            .map_err(|e| format!("SenseVoice text_norm error: {e}"))?;

        let outputs = sess
            .run(ort::inputs![
                "x" => x_tensor,
                "x_length" => len_tensor,
                "language" => lang_tensor,
                "text_norm" => norm_tensor
            ])
            .map_err(|e| format!("SenseVoice run failed: {e}"))?;
        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("SenseVoice extract logits failed: {e}"))?;
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        if dims.len() != 3 || dims[2] == 0 {
            return Ok(String::new());
        }
        let steps = dims[1];
        let vocab = dims[2];
        let mut ids = Vec::with_capacity(steps);
        for t in 0..steps {
            let row = &logits[t * vocab..(t + 1) * vocab];
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i;
                }
            }
            ids.push(best_id);
        }
        Ok(ctc_greedy_decode(&ids, &self.tokens))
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

pub const ACTION_VEC_DIM: usize = 16;

/// Encode a desktop wire action into the 16-dim normalized vector matching Python Mini-JEPA predictor.
pub fn encode_action_vec_16(action: &str) -> [f32; ACTION_VEC_DIM] {
    let mut vec = [0.0f32; ACTION_VEC_DIM];
    let parts: Vec<&str> = action.split_whitespace().collect();
    if parts.is_empty() {
        return vec;
    }
    let verb = parts[0].to_ascii_lowercase();
    let verb_idx = match verb.as_str() {
        "click" => Some(0),
        "double_click" => Some(1),
        "right_click" => Some(2),
        "move" => Some(3),
        "drag" => Some(4),
        "scroll" => Some(5),
        "type" => Some(6),
        "hotkey" => Some(7),
        "press" => Some(8),
        "open_app" | "open_url" => Some(9),
        _ => None,
    };
    if let Some(i) = verb_idx {
        vec[i] = 1.0;
    }

    if matches!(verb.as_str(), "click" | "double_click" | "right_click" | "move") && parts.len() >= 3
    {
        if let (Ok(x), Ok(y)) = (parts[1].parse::<f32>(), parts[2].parse::<f32>()) {
            vec[10] = (x / 1920.0).clamp(0.0, 1.0);
            vec[11] = (y / 1080.0).clamp(0.0, 1.0);
        }
    } else if verb == "scroll" && parts.len() >= 3 {
        if let (Ok(dx), Ok(dy)) = (parts[1].parse::<f32>(), parts[2].parse::<f32>()) {
            vec[12] = (dx / 1000.0).clamp(-1.0, 1.0);
            vec[13] = (dy / 1000.0).clamp(-1.0, 1.0);
        }
    } else if verb == "type" && parts.len() >= 2 {
        let rest = action.trim().strip_prefix(parts[0]).unwrap_or("").trim();
        vec[14] = (rest.chars().count() as f32 / 64.0).clamp(0.0, 1.0);
    } else if verb == "hotkey" && parts.len() >= 2 {
        let low = parts[1].to_ascii_lowercase();
        if low.contains("ctrl") || low.contains("alt") || low.contains("win") {
            vec[15] = 1.0;
        }
    }
    vec
}

#[derive(Debug, Clone)]
pub struct RustLatentSurprise {
    pub surprise: f32,
    pub anomalous: bool,
    #[allow(dead_code)]
    pub elapsed_ms: f32,
}

#[derive(Debug, Clone)]
pub struct RustLatentImagination {
    pub expected_delta: f32,
    pub likely_noop: bool,
    pub backend: &'static str,
    pub elapsed_ms: f32,
}

pub struct RustLatentPredictor {
    model_path: PathBuf,
    safetensors_path: PathBuf,
    safetensors_mtime: Option<std::time::SystemTime>,
    session: Option<Session>,
    native_runtime: Option<yu_jepa_train::weights::JepaRuntime>,
    surprise_threshold: f32,
}

impl RustLatentPredictor {
    pub fn new(model_path: Option<PathBuf>, surprise_threshold: f32) -> Self {
        let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
        let models_dir = PathBuf::from(home).join(".yu-control").join("models");
        let threshold = surprise_threshold.clamp(0.005, 1.5);
        // Single authoritative default source: `latent_predictor_v3.safetensors` only.
        // Explicit custom `.onnx` path is only honored when passed by caller/tests.
        let (onnx_path, st_path) = match model_path {
            Some(p)
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("onnx")) =>
            {
                (p, PathBuf::new())
            }
            Some(p) => (PathBuf::new(), p),
            None => (
                PathBuf::new(),
                models_dir.join("latent_predictor_v3.safetensors"),
            ),
        };
        Self {
            model_path: onnx_path,
            safetensors_path: st_path,
            safetensors_mtime: None,
            session: None,
            native_runtime: None,
            surprise_threshold: threshold,
        }
    }

    pub fn is_model_present(&self) -> bool {
        (!self.safetensors_path.as_os_str().is_empty() && self.safetensors_path.is_file())
            || (!self.model_path.as_os_str().is_empty() && self.model_path.is_file())
    }

    pub fn active_backend_label(&self) -> &'static str {
        if !self.safetensors_path.as_os_str().is_empty() && self.safetensors_path.is_file() {
            "JEPA v3"
        } else if !self.model_path.as_os_str().is_empty() && self.model_path.is_file() {
            "JEPA ONNX"
        } else {
            "JEPA OFF"
        }
    }

    /// Hot-reload SafeTensors weights if the background auto-evolve daemon updated them on disk.
    pub fn reload_if_updated(&mut self) {
        if let Ok(meta) = std::fs::metadata(&self.safetensors_path) {
            if let Ok(mtime) = meta.modified() {
                if self.safetensors_mtime != Some(mtime) {
                    self.native_runtime = None;
                    self.safetensors_mtime = Some(mtime);
                }
            }
        }
    }

    pub fn unload(&mut self) {
        self.session = None;
        self.native_runtime = None;
    }

    /// Pre-action 1-step MPC imagination: predict expected latent shift before injecting input.
    pub fn imagine_next(
        &mut self,
        z_pre: &[f32],
        action: &str,
    ) -> Result<RustLatentImagination, String> {
        let t0 = Instant::now();
        if z_pre.len() != 384 {
            return Err(format!("expected 384-dim z_pre, got {}", z_pre.len()));
        }
        self.reload_if_updated();
        let mut z_norm = z_pre.to_vec();
        l2_normalize(&mut z_norm);

        if self.safetensors_path.is_file() {
            if self.native_runtime.is_none() {
                let rt = yu_jepa_train::weights::JepaRuntime::load(
                    &self.safetensors_path,
                    self.surprise_threshold,
                )?;
                self.native_runtime = Some(rt);
            }
            if let Some(rt) = self.native_runtime.as_ref() {
                let z_pred = rt.predict_next(&z_norm, action, 1920.0, 1080.0);
                let expected_delta = cosine_distance(&z_norm, &z_pred);
                return Ok(RustLatentImagination {
                    expected_delta,
                    likely_noop: expected_delta < 0.004,
                    backend: "jepa_v3_safetensors",
                    elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
                });
            }
        }

        let z_tensor = Tensor::from_array(([1usize, 384], z_norm.clone()))
            .map_err(|e| format!("imagine z_pre tensor failed: {e}"))?;
        let act_tensor = Tensor::from_array((
            [1usize, ACTION_VEC_DIM],
            encode_action_vec_16(action).to_vec(),
        ))
        .map_err(|e| format!("imagine action tensor failed: {e}"))?;
        let sess = self.ensure_session()?;
        let outputs = sess
            .run(ort::inputs![z_tensor, act_tensor])
            .map_err(|e| format!("imagine run failed: {e}"))?;
        let (_, pred_data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("imagine extract failed: {e}"))?;
        let mut z_pred = pred_data.to_vec();
        l2_normalize(&mut z_pred);
        let expected_delta = cosine_distance(&z_norm, &z_pred);
        Ok(RustLatentImagination {
            expected_delta,
            likely_noop: expected_delta < 0.004,
            backend: "jepa_r10_onnx",
            elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        })
    }

    fn ensure_session(&mut self) -> Result<&mut Session, String> {
        if self.session.is_none() {
            if !self.model_path.is_file() {
                return Err(format!(
                    "Mini-JEPA predictor ONNX not found: {}",
                    self.model_path.display()
                ));
            }
            let env = ensure_ort_env()?;
            let mut builder = Session::builder(env)
                .map_err(|e| format!("ort predictor builder failed: {e}"))?
                .with_intra_threads(1)
                .map_err(|e| format!("ort predictor threads failed: {e}"))?;
            let sess = builder
                .commit_from_file(&self.model_path)
                .map_err(|e| format!("ort load predictor failed: {e}"))?;
            self.session = Some(sess);
        }
        self.session
            .as_mut()
            .ok_or_else(|| "predictor session missing".into())
    }

    pub fn compute_surprise(
        &mut self,
        z_pre: &[f32],
        action: &str,
        z_post: &[f32],
    ) -> Result<RustLatentSurprise, String> {
        let t0 = Instant::now();
        if z_pre.len() != 384 || z_post.len() != 384 {
            return Err(format!(
                "expected 384-dim embeddings, got {} and {}",
                z_pre.len(),
                z_post.len()
            ));
        }
        let threshold = self.surprise_threshold;
        self.reload_if_updated();

        // Dual-engine routing: prefer pure-Rust SafeTensors (AdaLN-Zero + SIGReg, zero ONNX overhead)
        // when present, falling back transparently to ONNX Runtime (`latent_predictor.onnx`).
        if self.safetensors_path.is_file() {
            if self.native_runtime.is_none() {
                let rt = yu_jepa_train::weights::JepaRuntime::load(&self.safetensors_path, threshold)?;
                self.native_runtime = Some(rt);
            }
            if let Some(rt) = self.native_runtime.as_ref() {
                let sc = rt.compute_surprise(z_pre, action, z_post, 1920.0, 1080.0);
                return Ok(RustLatentSurprise {
                    surprise: sc.surprise,
                    anomalous: sc.anomalous,
                    elapsed_ms: sc.elapsed_ms,
                });
            }
        }

        let z_tensor = Tensor::from_array(([1usize, 384], z_pre.to_vec()))
            .map_err(|e| format!("predictor z_pre tensor failed: {e}"))?;
        let act_tensor = Tensor::from_array(([1usize, ACTION_VEC_DIM], encode_action_vec_16(action).to_vec()))
            .map_err(|e| format!("predictor action tensor failed: {e}"))?;
        let sess = self.ensure_session()?;
        let outputs = sess
            .run(ort::inputs![z_tensor, act_tensor])
            .map_err(|e| format!("predictor run failed: {e}"))?;
        let (_, pred_data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("predictor extract failed: {e}"))?;
        let mut z_pred = pred_data.to_vec();
        l2_normalize(&mut z_pred);

        let surprise = cosine_distance(&z_pred, z_post);
        Ok(RustLatentSurprise {
            surprise,
            anomalous: surprise > threshold,
            elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ctc_greedy_decode, encode_action_vec_16, RustDinov2Verifier, RustLatentPredictor,
        RustSileroVad, ACTION_VEC_DIM,
    };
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

    #[test]
    fn ort_silero_vad_and_sensevoice_real_onnx_run_cleanly() {
        let mut vad = RustSileroVad::new(None, 0.45);
        let silence = vec![0i16; 512];
        let prob_sil = vad.speech_probability(&silence);
        assert!(prob_sil < 0.45);

        let mut asr = super::RustSenseVoiceAsr::new(None, None);
        if asr.is_ready() {
            let pcm = vec![0i16; 16000];
            let txt = asr.transcribe_pcm16(&pcm).unwrap();
            assert!(txt.len() <= 64);
        }
    }

    #[test]
    fn action_vector_encoding_and_predictor_missing_check_work() {
        let v_click = encode_action_vec_16("click 960 540");
        assert_eq!(v_click.len(), ACTION_VEC_DIM);
        assert_eq!(v_click[0], 1.0);
        assert!((v_click[10] - 0.5).abs() < 1e-3);
        assert!((v_click[11] - 0.5).abs() < 1e-3);

        let v_hk = encode_action_vec_16("hotkey ctrl+s");
        assert_eq!(v_hk[7], 1.0);
        assert_eq!(v_hk[15], 1.0);

        let pred = RustLatentPredictor::new(
            Some(std::path::PathBuf::from("nonexistent_predictor.onnx")),
            0.45,
        );
        assert!(!pred.is_model_present());
    }

    #[test]
    fn rust_latent_predictor_loads_native_safetensors_without_onnx() {
        let cfg = yu_jepa_train::adaln::PredictorConfig {
            embed_dim: 384,
            action_dim: yu_jepa_train::action::ACTION_DIM,
            hidden_dim: 64,
            mlp_dim: 128,
            num_blocks: 1,
            sigreg_dim: 16,
        };
        let model = yu_jepa_train::adaln::AdaLNJepaPredictor::init(cfg, 20261229);
        let tmp_path = std::env::temp_dir().join("yu_test_jepa_native_v3.safetensors");
        yu_jepa_train::weights::save_safetensors(&model, &tmp_path, false, None)
            .expect("save safetensors");

        let mut pred = RustLatentPredictor::new(Some(tmp_path.clone()), 0.03);
        assert!(pred.is_model_present());
        let z0 = vec![0.1f32; 384];
        let z1 = vec![0.1f32; 384];
        let out = pred
            .compute_surprise(&z0, "click 640 360", &z1)
            .expect("native safetensors surprise");
        assert!(out.surprise.is_finite());
        assert!(out.elapsed_ms < 50.0);

        let img = pred
            .imagine_next(&z0, "click 640 360")
            .expect("native safetensors mpc imagination");
        assert_eq!(img.backend, "jepa_v3_safetensors");
        assert!(img.expected_delta.is_finite());
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn resolve_sensevoice_and_probe_if_installed() {
        let vad_p = super::resolve_silero_vad_path();
        let sv_p = super::resolve_sensevoice_model_paths();
        eprintln!("[DIAG] vad_path={:?} sv_paths={:?}", vad_p, sv_p);
        if sv_p.is_some() {
            let mut vad = super::RustSileroVad::new(None, 0.45);
            let prob = vad.speech_probability(&[0i16; 512]);
            let mut asr = super::RustSenseVoiceAsr::new(None, None);
            eprintln!("[DIAG] vad_prob={} asr_ready={}", prob, asr.is_ready());
            if asr.is_ready() {
                let res = asr.transcribe_pcm16(&[0i16; 8000]);
                eprintln!("[DIAG] asr_silence_res={:?}", res);
            }
        }
    }
}
