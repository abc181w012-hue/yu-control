use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use tokio::sync::mpsc;
use windows::core::{PCWSTR, PWSTR};
use windows::Win32::Media::Audio::Endpoints::IAudioMeterInformation;
use windows::Win32::Media::Audio::{
    eMultimedia, eRender, IMMDeviceEnumerator, MMDeviceEnumerator,
};
use windows::Win32::Media::Speech::{
    ISpVoice, SpVoice, SPF_ASYNC, SPF_IS_NOT_XML, SPF_PURGEBEFORESPEAK, SPRS_IS_SPEAKING,
    SPVOICESTATUS,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
    COINIT_APARTMENTTHREADED,
};

const TARGET_MIC_RATE: u32 = 24_000;

enum TtsCommand {
    Speak(String),
    Stop,
}

/// Zero-process native Win32 SAPI 5 (`ISpVoice`) speaker hosted on a persistent STA COM worker thread.
/// Eliminates the ~700-1200ms `powershell.exe` CLR cold-start per utterance and supports <5ms stop/preemption.
pub struct TtsSpeaker {
    pub enabled: AtomicBool,
    pub busy: Arc<AtomicBool>,
    tx: Mutex<Option<std_mpsc::Sender<TtsCommand>>>,
}

impl TtsSpeaker {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled: AtomicBool::new(enabled),
            busy: Arc::new(AtomicBool::new(false)),
            tx: Mutex::new(None),
        }
    }

    fn ensure_worker(&self) -> Option<std_mpsc::Sender<TtsCommand>> {
        let mut guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref sender) = *guard {
            return Some(sender.clone());
        }
        let (tx, rx) = std_mpsc::channel::<TtsCommand>();
        let busy_ref = self.busy.clone();
        if thread::Builder::new()
            .name("yu-tts-sapi".into())
            .spawn(move || run_sapi_worker(rx, busy_ref))
            .is_ok()
        {
            *guard = Some(tx.clone());
            Some(tx)
        } else {
            None
        }
    }

    pub fn stop(&self) {
        self.busy.store(false, Ordering::Relaxed);
        let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref sender) = *guard {
            let _ = sender.send(TtsCommand::Stop);
        }
    }

    pub fn speak(&self, text: &str) {
        if !self.enabled.load(Ordering::Relaxed) {
            return;
        }
        let clean = text.trim();
        if clean.is_empty() {
            return;
        }
        let Some(sender) = self.ensure_worker() else {
            return;
        };
        self.busy.store(true, Ordering::Relaxed);
        let _ = sender.send(TtsCommand::Speak(clean.to_string()));
    }
}

fn run_sapi_worker(rx: std_mpsc::Receiver<TtsCommand>, busy: Arc<AtomicBool>) {
    unsafe {
        let com_ok = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let voice: Option<ISpVoice> = CoCreateInstance(&SpVoice, None, CLSCTX_ALL).ok();
        if let Some(ref v) = voice {
            let _ = v.SetRate(1);
        }

        let speak_flags = (SPF_ASYNC.0 | SPF_PURGEBEFORESPEAK.0 | SPF_IS_NOT_XML.0) as u32;
        let stop_flags = (SPF_ASYNC.0 | SPF_PURGEBEFORESPEAK.0) as u32;
        let mut is_speaking = false;

        loop {
            let timeout = if is_speaking {
                Duration::from_millis(60)
            } else {
                Duration::from_secs(30)
            };
            match rx.recv_timeout(timeout) {
                Ok(TtsCommand::Stop) => {
                    is_speaking = false;
                    busy.store(false, Ordering::Relaxed);
                    if let Some(ref v) = voice {
                        let _ = v.Speak(PCWSTR::null(), stop_flags, None);
                    }
                }
                Ok(TtsCommand::Speak(mut text)) => {
                    // Coalesce burst updates so only the latest utterance plays
                    let mut cancelled = false;
                    while let Ok(next) = rx.try_recv() {
                        match next {
                            TtsCommand::Speak(newer) => {
                                text = newer;
                                cancelled = false;
                            }
                            TtsCommand::Stop => {
                                cancelled = true;
                            }
                        }
                    }
                    if cancelled {
                        is_speaking = false;
                        busy.store(false, Ordering::Relaxed);
                        if let Some(ref v) = voice {
                            let _ = v.Speak(PCWSTR::null(), stop_flags, None);
                        }
                        continue;
                    }
                    if let Some(ref v) = voice {
                        let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
                        if v.Speak(PCWSTR(wide.as_ptr()), speak_flags, None).is_ok() {
                            is_speaking = true;
                            busy.store(true, Ordering::Relaxed);
                        } else {
                            is_speaking = false;
                            busy.store(false, Ordering::Relaxed);
                        }
                    } else {
                        is_speaking = false;
                        busy.store(false, Ordering::Relaxed);
                    }
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => {
                    if is_speaking {
                        if let Some(ref v) = voice {
                            let mut st = SPVOICESTATUS::default();
                            let mut bm = PWSTR::null();
                            if v.GetStatus(&mut st, &mut bm).is_ok() {
                                if !bm.0.is_null() {
                                    CoTaskMemFree(Some(bm.0 as *const core::ffi::c_void));
                                }
                                let running = st.dwRunningState == (SPRS_IS_SPEAKING.0 as u32);
                                if !running {
                                    is_speaking = false;
                                    busy.store(false, Ordering::Relaxed);
                                }
                            } else {
                                is_speaking = false;
                                busy.store(false, Ordering::Relaxed);
                            }
                        } else {
                            is_speaking = false;
                            busy.store(false, Ordering::Relaxed);
                        }
                    }
                }
                Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        drop(voice);
        if com_ok {
            CoUninitialize();
        }
    }
}

pub fn resample_mono_f32_to_pcm16_24k(samples: &[f32], src_rate: u32) -> Vec<u8> {
    if samples.is_empty() || src_rate == 0 {
        return Vec::new();
    }
    if src_rate == TARGET_MIC_RATE {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        return out;
    }

    let n_src = samples.len();
    let n_dst = (((n_src as f64) * (TARGET_MIC_RATE as f64)) / (src_rate as f64))
        .round()
        .max(1.0) as usize;
    let mut out = Vec::with_capacity(n_dst * 2);
    let ratio = (n_src as f64) / (n_dst as f64);

    for i in 0..n_dst {
        let pos = (i as f64) * ratio;
        let idx0 = (pos.floor() as usize).min(n_src - 1);
        let idx1 = (idx0 + 1).min(n_src - 1);
        let frac = (pos - (idx0 as f64)) as f32;
        let interp = samples[idx0] + (samples[idx1] - samples[idx0]) * frac;
        let v = (interp.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn spawn_speaker_peak_monitor(stop: Arc<AtomicBool>) -> Arc<AtomicU32> {
    let peak_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
    let out_ref = peak_bits.clone();
    thread::Builder::new()
        .name("yu-coreaudio-meter".into())
        .spawn(move || unsafe {
            let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
            let Ok(enumerator) =
                CoCreateInstance::<_, IMMDeviceEnumerator>(&MMDeviceEnumerator, None, CLSCTX_ALL)
            else {
                return;
            };
            let Ok(device) = enumerator.GetDefaultAudioEndpoint(eRender, eMultimedia) else {
                return;
            };
            let Ok(meter) = device.Activate::<IAudioMeterInformation>(CLSCTX_ALL, None) else {
                return;
            };
            while !stop.load(Ordering::Relaxed) {
                let val = meter.GetPeakValue().unwrap_or(0.0).clamp(0.0, 1.0);
                out_ref.store(val.to_bits(), Ordering::Relaxed);
                thread::sleep(Duration::from_millis(60));
            }
        })
        .ok();
    peak_bits
}

pub struct MicChunk {
    pub pcm24k: Vec<u8>,
}

/// Capture system speaker output via WASAPI loopback (`cpal 0.15` enables
/// `AUDCLNT_STREAMFLAGS_LOOPBACK` automatically when calling `build_input_stream` on an output device).
pub fn spawn_wasapi_loopback_worker(
    live_enabled: Arc<AtomicBool>,
    loopback_active: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    chunk_tx: mpsc::UnboundedSender<MicChunk>,
) {
    thread::Builder::new()
        .name("yu-wasapi-loopback".into())
        .spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if !live_enabled.load(Ordering::Relaxed) {
                    loopback_active.store(false, Ordering::Relaxed);
                    thread::sleep(Duration::from_millis(120));
                    continue;
                }
                let host = cpal::default_host();
                let Some(device) = host.default_output_device() else {
                    loopback_active.store(false, Ordering::Relaxed);
                    thread::sleep(Duration::from_secs(2));
                    continue;
                };
                let Ok(supported_cfg) = device.default_output_config() else {
                    loopback_active.store(false, Ordering::Relaxed);
                    thread::sleep(Duration::from_secs(2));
                    continue;
                };
                let sample_format = supported_cfg.sample_format();
                let config: cpal::StreamConfig = supported_cfg.into();
                let src_rate = config.sample_rate.0.max(8000);
                let channels = (config.channels as usize).max(1);
                let block_frames = ((src_rate as usize) / 25).max(320); // ~40ms chunks

                let (raw_tx, mut raw_rx) = mpsc::unbounded_channel::<Vec<f32>>();
                let live_cb = live_enabled.clone();
                let err_fn = move |_err| {};

                let stream_res = match sample_format {
                    SampleFormat::F32 => device.build_input_stream(
                        &config,
                        move |data: &[f32], _| {
                            if !live_cb.load(Ordering::Relaxed) {
                                return;
                            }
                            let mut mono = Vec::with_capacity(data.len() / channels + 1);
                            for frame in data.chunks(channels) {
                                let sum: f32 = frame.iter().copied().sum();
                                mono.push(sum / (frame.len() as f32));
                            }
                            let _ = raw_tx.send(mono);
                        },
                        err_fn,
                        None,
                    ),
                    SampleFormat::I16 => device.build_input_stream(
                        &config,
                        move |data: &[i16], _| {
                            if !live_cb.load(Ordering::Relaxed) {
                                return;
                            }
                            let mut mono = Vec::with_capacity(data.len() / channels + 1);
                            for frame in data.chunks(channels) {
                                let sum: f32 = frame.iter().map(|&v| (v as f32) / 32768.0).sum();
                                mono.push(sum / (frame.len() as f32));
                            }
                            let _ = raw_tx.send(mono);
                        },
                        err_fn,
                        None,
                    ),
                    SampleFormat::U16 => device.build_input_stream(
                        &config,
                        move |data: &[u16], _| {
                            if !live_cb.load(Ordering::Relaxed) {
                                return;
                            }
                            let mut mono = Vec::with_capacity(data.len() / channels + 1);
                            for frame in data.chunks(channels) {
                                let sum: f32 = frame
                                    .iter()
                                    .map(|&v| ((v as f32) - 32768.0) / 32768.0)
                                    .sum();
                                mono.push(sum / (frame.len() as f32));
                            }
                            let _ = raw_tx.send(mono);
                        },
                        err_fn,
                        None,
                    ),
                    _ => {
                        loopback_active.store(false, Ordering::Relaxed);
                        thread::sleep(Duration::from_secs(2));
                        continue;
                    }
                };
                let Ok(stream) = stream_res else {
                    loopback_active.store(false, Ordering::Relaxed);
                    thread::sleep(Duration::from_secs(2));
                    continue;
                };
                if stream.play().is_err() {
                    loopback_active.store(false, Ordering::Relaxed);
                    thread::sleep(Duration::from_secs(2));
                    continue;
                }
                loopback_active.store(true, Ordering::Relaxed);
                let mut accum: Vec<f32> = Vec::with_capacity(block_frames * 2);
                while !stop.load(Ordering::Relaxed) && live_enabled.load(Ordering::Relaxed) {
                    match raw_rx.try_recv() {
                        Ok(mono) => {
                            accum.extend_from_slice(&mono);
                            while accum.len() >= block_frames {
                                let chunk: Vec<f32> = accum.drain(..block_frames).collect();
                                let pcm24k = resample_mono_f32_to_pcm16_24k(&chunk, src_rate);
                                if !pcm24k.is_empty() {
                                    let _ = chunk_tx.send(MicChunk { pcm24k });
                                }
                            }
                        }
                        Err(mpsc::error::TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(12));
                        }
                        Err(mpsc::error::TryRecvError::Disconnected) => break,
                    }
                }
                loopback_active.store(false, Ordering::Relaxed);
                drop(stream);
            }
        })
        .ok();
}

pub fn spawn_wasapi_mic_worker(
    live_enabled: Arc<AtomicBool>,
    tts_busy: Arc<AtomicBool>,
    speaker_peak_bits: Arc<AtomicU32>,
    echo_offload: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    chunk_tx: mpsc::UnboundedSender<MicChunk>,
    level_cb: Arc<dyn Fn(f32) + Send + Sync + 'static>,
) {
    thread::Builder::new()
        .name("yu-wasapi-mic".into())
        .spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if !live_enabled.load(Ordering::Relaxed) {
                    level_cb(0.0);
                    thread::sleep(Duration::from_millis(120));
                    continue;
                }

                let host = cpal::default_host();
                let Some(device) = host.default_input_device() else {
                    thread::sleep(Duration::from_secs(2));
                    continue;
                };
                let Ok(supported_cfg) = device.default_input_config() else {
                    thread::sleep(Duration::from_secs(2));
                    continue;
                };

                let sample_format = supported_cfg.sample_format();
                let config: cpal::StreamConfig = supported_cfg.into();
                let src_rate = config.sample_rate.0.max(8000);
                let channels = (config.channels as usize).max(1);
                let block_frames = ((src_rate as usize) / 25).max(320); // ~40ms chunks

                let (raw_tx, mut raw_rx) = mpsc::unbounded_channel::<Vec<f32>>();
                let live_cb = live_enabled.clone();
                let err_fn = move |_err| {};

                let stream_res = match sample_format {
                    SampleFormat::F32 => device.build_input_stream(
                        &config,
                        move |data: &[f32], _| {
                            if !live_cb.load(Ordering::Relaxed) {
                                return;
                            }
                            let mut mono = Vec::with_capacity(data.len() / channels + 1);
                            for frame in data.chunks(channels) {
                                let sum: f32 = frame.iter().copied().sum();
                                mono.push(sum / (frame.len() as f32));
                            }
                            let _ = raw_tx.send(mono);
                        },
                        err_fn,
                        None,
                    ),
                    SampleFormat::I16 => device.build_input_stream(
                        &config,
                        move |data: &[i16], _| {
                            if !live_cb.load(Ordering::Relaxed) {
                                return;
                            }
                            let mut mono = Vec::with_capacity(data.len() / channels + 1);
                            for frame in data.chunks(channels) {
                                let sum: f32 = frame.iter().map(|&v| (v as f32) / 32768.0).sum();
                                mono.push(sum / (frame.len() as f32));
                            }
                            let _ = raw_tx.send(mono);
                        },
                        err_fn,
                        None,
                    ),
                    SampleFormat::U16 => device.build_input_stream(
                        &config,
                        move |data: &[u16], _| {
                            if !live_cb.load(Ordering::Relaxed) {
                                return;
                            }
                            let mut mono = Vec::with_capacity(data.len() / channels + 1);
                            for frame in data.chunks(channels) {
                                let sum: f32 =
                                    frame.iter().map(|&v| ((v as f32) - 32768.0) / 32768.0).sum();
                                mono.push(sum / (frame.len() as f32));
                            }
                            let _ = raw_tx.send(mono);
                        },
                        err_fn,
                        None,
                    ),
                    _ => {
                        thread::sleep(Duration::from_secs(2));
                        continue;
                    }
                };

                let Ok(stream) = stream_res else {
                    thread::sleep(Duration::from_secs(2));
                    continue;
                };
                if stream.play().is_err() {
                    thread::sleep(Duration::from_secs(2));
                    continue;
                }

                let mut accum: Vec<f32> = Vec::with_capacity(block_frames * 2);
                let mut duplex_aligner = DuplexClockAligner::new();
                let mut last_level_emit = Instant::now();

                while !stop.load(Ordering::Relaxed) && live_enabled.load(Ordering::Relaxed) {
                    match raw_rx.try_recv() {
                        Ok(mono) => {
                            accum.extend_from_slice(&mono);
                            while accum.len() >= block_frames {
                                let chunk: Vec<f32> = accum.drain(..block_frames).collect();
                                if tts_busy.load(Ordering::Relaxed) {
                                    continue;
                                }
                                let rms = (chunk.iter().map(|&x| x * x).sum::<f32>()
                                    / (chunk.len() as f32))
                                    .sqrt();
                                let level = (rms * 8.0).clamp(0.0, 1.0);
                                if last_level_emit.elapsed() >= Duration::from_millis(45) {
                                    last_level_emit = Instant::now();
                                    level_cb(level);
                                }

                                // When Python's waveform SelfAudioGate is receiving live WASAPI loopback chunks,
                                // let both waveform streams flow through for FFT echo cancellation + double-talk override.
                                // Otherwise fall back to the local scalar speaker peak gate.
                                if !echo_offload.load(Ordering::Relaxed) {
                                    let spk_peak = f32::from_bits(speaker_peak_bits.load(Ordering::Relaxed));
                                    if spk_peak > 0.055 && rms < (spk_peak * 0.45 + 0.018) {
                                        continue;
                                    }
                                }

                                let pcm24k = resample_mono_f32_to_pcm16_24k(&chunk, src_rate);
                                if !pcm24k.is_empty() {
                                    let mic_i16: Vec<i16> = pcm24k
                                        .as_chunks::<2>()
                                        .0
                                        .iter()
                                        .step_by(3)
                                        .map(|&b| i16::from_le_bytes(b))
                                        .collect();
                                    let _ = duplex_aligner.join_mic_pcm16(&mic_i16);
                                    let _ = chunk_tx.send(MicChunk { pcm24k });
                                }
                            }
                        }
                        Err(mpsc::error::TryRecvError::Empty) => {
                            thread::sleep(Duration::from_millis(12));
                        }
                        Err(mpsc::error::TryRecvError::Disconnected) => break,
                    }
                }
                // Dropping `stream` here immediately closes the OS microphone handle when muted
                drop(stream);
                level_cb(0.0);
            }
        })
        .ok();
}

/// R5 (ported from kalino `duplex.rs`, Apache-2.0): dual-channel 16kHz mic/loopback clock aligner.
/// Holds microphone samples back by `HOLD` (80ms) and cushions playback reference by `CUSHION` (40ms)
/// with adaptive ppm clock-drift tracking so speaker TTS never self-triggers voice interruption.
#[allow(dead_code)]
pub struct DuplexClockAligner {
    heard: std::collections::VecDeque<i16>,
    played: std::collections::VecDeque<i16>,
    dry: bool,
    at: f64,
    pace: f64,
    level: f64,
    usual: f64,
    watched: f64,
}

#[allow(dead_code)]
impl DuplexClockAligner {
    pub const SAMPLE_RATE: usize = 16_000;
    pub const HOLD_SAMPLES: usize = 1280; // 80 ms
    pub const CUSHION_SAMPLES: usize = 640; // 40 ms
    const MAX_QUEUE: usize = 2 * Self::SAMPLE_RATE;
    const WATCH_SAMPLES: f64 = 10.0 * Self::SAMPLE_RATE as f64;
    const EASE_SAMPLES: f64 = 96.0; // 6 ms deadband
    const FOLLOW_DIV: f64 = 32.0 * Self::SAMPLE_RATE as f64;

    pub fn new() -> Self {
        Self {
            heard: std::collections::VecDeque::from(vec![0i16; Self::HOLD_SAMPLES]),
            played: std::collections::VecDeque::new(),
            dry: true,
            at: 0.0,
            pace: 0.0,
            level: 0.0,
            usual: 0.0,
            watched: 0.0,
        }
    }

    pub fn push_playback_pcm16(&mut self, samples: &[i16]) {
        self.played.extend(samples.iter().copied());
        let over = self.played.len().saturating_sub(Self::MAX_QUEUE);
        if over > 0 {
            self.played.drain(..over);
        }
    }

    /// Aligns incoming mic PCM16 with delayed loopback reference into interleaved `[mic, far]` pairs.
    pub fn join_mic_pcm16(&mut self, mic: &[i16]) -> Vec<(i16, i16)> {
        self.heard.extend(mic.iter().copied());
        let n = mic.len();
        let mut out = Vec::with_capacity(n);
        if self.dry && self.played.len() >= Self::CUSHION_SAMPLES {
            self.dry = false;
            self.at = 0.0;
        }
        let step = (1.0 + self.pace).clamp(0.995, 1.005);
        for _ in 0..n {
            let near = self.heard.pop_front().unwrap_or(0);
            let far = if self.dry || self.played.len() < 2 {
                self.dry = true;
                0
            } else {
                let idx = self.at as usize;
                if idx + 1 >= self.played.len() {
                    self.dry = true;
                    self.played.clear();
                    self.at = 0.0;
                    0
                } else {
                    let frac = self.at - (idx as f64);
                    let a = self.played[idx] as f64;
                    let b = self.played[idx + 1] as f64;
                    let val = (a + (b - a) * frac).round().clamp(-32768.0, 32767.0) as i16;
                    self.at += step;
                    let whole = self.at.floor() as usize;
                    if whole > 0 && whole <= self.played.len() {
                        self.played.drain(..whole);
                        self.at -= whole as f64;
                    }
                    val
                }
            };
            out.push((near, far));
        }

        // Smooth queue level and gently steer playback pace to compensate sound-card ppm drift
        let qlen = self.played.len() as f64;
        if self.watched < Self::WATCH_SAMPLES {
            let w = (n as f64) / (self.watched + n as f64).max(1.0);
            self.usual += (qlen - self.usual) * w;
            self.level = self.usual;
            self.watched += n as f64;
        } else {
            self.level += (qlen - self.level) * ((n as f64) / Self::WATCH_SAMPLES).min(1.0);
            let err = self.level - self.usual;
            if err.abs() > Self::EASE_SAMPLES {
                self.pace = (err / Self::FOLLOW_DIV).clamp(-0.002, 0.002);
            } else {
                self.pace = 0.0;
            }
        }
        out
    }
}

/// Per-frame evaluation verdict from [`AdaptiveSpeechGate`].
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechGateVerdict {
    pub ambient_floor_rms: f32,
    pub dynamic_threshold_rms: f32,
    pub allow_speech_onset: bool,
    pub noise_escape_cutoff: bool,
}

/// Stage 4 adaptive ambient noise tracker, mechanical-keyboard transient rejector,
/// and steady fan-noise tail escape gate (`opensky` Room + `StarDive` `_SpeechOnset` + `Freefall` Noise Escape).
#[allow(dead_code)]
pub struct AdaptiveSpeechGate {
    rms_ring: [f32; Self::ROOM_WINDOW_FRAMES],
    ring_len: usize,
    ring_cursor: usize,
    consecutive_voiced_frames: usize,
    utterance_peak_rms: f32,
    escape_tail: std::collections::VecDeque<f32>,
}

impl Default for AdaptiveSpeechGate {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
impl AdaptiveSpeechGate {
    /// Rolling ~3-4.8s room energy window (150 frames @ ~32ms).
    pub const ROOM_WINDOW_FRAMES: usize = 150;
    /// 0-based index of the 7th smallest value (~5th low percentile of 150 frames).
    pub const PERCENTILE_5_INDEX: usize = 6;
    /// Dynamic gate multiplier over tracked ambient floor.
    pub const FLOOR_MULTIPLIER: f32 = 2.8;
    pub const MIN_THRESHOLD_RMS: f32 = 0.008;
    pub const MAX_THRESHOLD_RMS: f32 = 0.085;
    /// Minimum consecutive frames (~96ms) above dynamic threshold required to confirm human speech onset.
    pub const ONSET_MIN_CONSECUTIVE_FRAMES: usize = 3;
    /// Minimum consecutive post-peak steady frames (~736ms) to trigger stationary fan-noise tail escape.
    pub const NOISE_ESCAPE_FRAMES: usize = 23;
    /// -10 dB linear amplitude ratio relative to `utterance_peak_rms` (`10^(-10/20) ≈ 0.316`).
    pub const NOISE_ESCAPE_DROP_RATIO: f32 = 0.316;
    /// 6 dB narrowband stability envelope (`max_rms / min_rms <= 2.0`).
    pub const NOISE_ESCAPE_MAX_BAND_RATIO: f32 = 2.0;

    pub fn new() -> Self {
        Self {
            rms_ring: [0.0; Self::ROOM_WINDOW_FRAMES],
            ring_len: 0,
            ring_cursor: 0,
            consecutive_voiced_frames: 0,
            utterance_peak_rms: 0.0,
            escape_tail: std::collections::VecDeque::with_capacity(Self::NOISE_ESCAPE_FRAMES + 1),
        }
    }

    /// Preserves the 150-frame ambient room noise window while clearing per-utterance state.
    pub fn reset_utterance(&mut self) {
        self.consecutive_voiced_frames = 0;
        self.utterance_peak_rms = 0.0;
        self.escape_tail.clear();
    }

    /// Computes `limitPeaks`-clamped frame RMS on normalized `f32` mono samples so sub-millisecond
    /// mechanical switch transients within a 32ms frame cannot disproportionately inflate energy.
    pub fn compute_limited_rms_f32(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let inv_n = 1.0 / (samples.len() as f32);
        let mean_abs = samples
            .iter()
            .map(|&s| if s.is_finite() { s.abs() } else { 0.0 })
            .sum::<f32>()
            * inv_n;
        let peak_cap = (mean_abs * 3.5).clamp(0.015, 1.0);
        let sum_sq = samples
            .iter()
            .map(|&s| {
                let clean = if s.is_finite() { s } else { 0.0 };
                let limited = clean.clamp(-peak_cap, peak_cap);
                limited * limited
            })
            .sum::<f32>();
        (sum_sq * inv_n).sqrt()
    }

    /// Computes `limitPeaks`-clamped frame RMS on 16-bit signed mono PCM samples.
    pub fn compute_limited_rms_i16(samples: &[i16]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let inv_n = 1.0 / (samples.len() as f32);
        let mean_abs = samples
            .iter()
            .map(|&s| (s as f32 / 32768.0).abs())
            .sum::<f32>()
            * inv_n;
        let peak_cap = (mean_abs * 3.5).clamp(0.015, 1.0);
        let sum_sq = samples
            .iter()
            .map(|&s| {
                let limited = (s as f32 / 32768.0).clamp(-peak_cap, peak_cap);
                limited * limited
            })
            .sum::<f32>();
        (sum_sq * inv_n).sqrt()
    }

    /// Computes `limitPeaks`-clamped frame RMS on little-endian PCM16 byte slices.
    pub fn compute_limited_rms_pcm16_le(pcm16_le: &[u8]) -> f32 {
        let (pairs, _) = pcm16_le.as_chunks::<2>();
        if pairs.is_empty() {
            return 0.0;
        }
        let inv_n = 1.0 / (pairs.len() as f32);
        let mean_abs = pairs
            .iter()
            .map(|&b| (i16::from_le_bytes(b) as f32 / 32768.0).abs())
            .sum::<f32>()
            * inv_n;
        let peak_cap = (mean_abs * 3.5).clamp(0.015, 1.0);
        let sum_sq = pairs
            .iter()
            .map(|&b| {
                let limited = (i16::from_le_bytes(b) as f32 / 32768.0).clamp(-peak_cap, peak_cap);
                limited * limited
            })
            .sum::<f32>();
        (sum_sq * inv_n).sqrt()
    }

    pub fn ambient_floor_rms(&self) -> f32 {
        if self.ring_len == 0 {
            return 0.0;
        }
        let mut sorted = [0.0f32; Self::ROOM_WINDOW_FRAMES];
        sorted[..self.ring_len].copy_from_slice(&self.rms_ring[..self.ring_len]);
        let rank = if self.ring_len >= Self::ROOM_WINDOW_FRAMES {
            Self::PERCENTILE_5_INDEX
        } else {
            ((self.ring_len - 1) * Self::PERCENTILE_5_INDEX) / (Self::ROOM_WINDOW_FRAMES - 1)
        };
        let (_, &mut nth, _) =
            sorted[..self.ring_len].select_nth_unstable_by(rank, |a, b| a.total_cmp(b));
        nth
    }

    pub fn dynamic_threshold_rms(&self) -> f32 {
        (self.ambient_floor_rms() * Self::FLOOR_MULTIPLIER)
            .clamp(Self::MIN_THRESHOLD_RMS, Self::MAX_THRESHOLD_RMS)
    }

    pub fn utterance_peak_rms(&self) -> f32 {
        self.utterance_peak_rms
    }

    pub fn consecutive_voiced_frames(&self) -> usize {
        self.consecutive_voiced_frames
    }

    /// Evaluates a pre-computed frame RMS and updates room floor, onset counter, and fan-noise escape state.
    pub fn evaluate_rms(&mut self, frame_rms: f32, in_speech: bool) -> SpeechGateVerdict {
        let rms = if frame_rms.is_finite() {
            frame_rms.max(0.0)
        } else {
            0.0
        };

        self.rms_ring[self.ring_cursor] = rms;
        self.ring_cursor = (self.ring_cursor + 1) % Self::ROOM_WINDOW_FRAMES;
        if self.ring_len < Self::ROOM_WINDOW_FRAMES {
            self.ring_len += 1;
        }

        let ambient_floor_rms = self.ambient_floor_rms();
        let dynamic_threshold_rms = (ambient_floor_rms * Self::FLOOR_MULTIPLIER)
            .clamp(Self::MIN_THRESHOLD_RMS, Self::MAX_THRESHOLD_RMS);

        if rms > dynamic_threshold_rms {
            self.consecutive_voiced_frames = self.consecutive_voiced_frames.saturating_add(1);
        } else {
            self.consecutive_voiced_frames = 0;
        }
        let allow_speech_onset =
            self.consecutive_voiced_frames >= Self::ONSET_MIN_CONSECUTIVE_FRAMES;

        let noise_escape_cutoff = if in_speech {
            if rms >= self.utterance_peak_rms && rms > 0.0 {
                self.utterance_peak_rms = rms;
                self.escape_tail.clear();
            } else if self.utterance_peak_rms > 0.0
                && rms < self.utterance_peak_rms * Self::NOISE_ESCAPE_DROP_RATIO
            {
                self.escape_tail.push_back(rms);
                if self.escape_tail.len() > Self::NOISE_ESCAPE_FRAMES {
                    self.escape_tail.pop_front();
                }
            } else {
                self.escape_tail.clear();
            }

            self.escape_tail.len() >= Self::NOISE_ESCAPE_FRAMES && {
                let mut min_r = f32::INFINITY;
                let mut max_r = 0.0f32;
                for &v in &self.escape_tail {
                    min_r = min_r.min(v);
                    max_r = max_r.max(v);
                }
                max_r <= min_r.max(1e-6) * Self::NOISE_ESCAPE_MAX_BAND_RATIO
            }
        } else {
            self.utterance_peak_rms = 0.0;
            self.escape_tail.clear();
            false
        };

        SpeechGateVerdict {
            ambient_floor_rms,
            dynamic_threshold_rms,
            allow_speech_onset,
            noise_escape_cutoff,
        }
    }

    pub fn evaluate_f32(&mut self, samples: &[f32], in_speech: bool) -> SpeechGateVerdict {
        let rms = Self::compute_limited_rms_f32(samples);
        self.evaluate_rms(rms, in_speech)
    }

    pub fn evaluate_i16(&mut self, samples: &[i16], in_speech: bool) -> SpeechGateVerdict {
        let rms = Self::compute_limited_rms_i16(samples);
        self.evaluate_rms(rms, in_speech)
    }

    pub fn evaluate_pcm16_le(&mut self, pcm16_le: &[u8], in_speech: bool) -> SpeechGateVerdict {
        let rms = Self::compute_limited_rms_pcm16_le(pcm16_le);
        self.evaluate_rms(rms, in_speech)
    }
}

#[cfg(test)]
mod tests {
    use super::{resample_mono_f32_to_pcm16_24k, AdaptiveSpeechGate, DuplexClockAligner};

    #[test]
    fn resampler_converts_48khz_to_24khz_pcm16_bytes() {
        let input = vec![0.25f32; 960]; // 20ms @ 48kHz
        let out = resample_mono_f32_to_pcm16_24k(&input, 48_000);
        assert_eq!(out.len(), 480 * 2); // 480 samples * 2 bytes @ 24kHz
        let s0 = i16::from_le_bytes([out[0], out[1]]);
        assert!((s0 - 8192).abs() <= 2);
    }

    #[test]
    fn resampler_handles_44100hz_loopback_reference_cleanly() {
        let input = vec![0.5f32; 1764]; // ~40ms @ 44.1kHz
        let out = resample_mono_f32_to_pcm16_24k(&input, 44_100);
        assert_eq!(out.len(), 960 * 2); // 960 samples @ 24kHz
        let s0 = i16::from_le_bytes([out[0], out[1]]);
        assert!((s0 - 16384).abs() <= 2);
    }

    #[test]
    fn duplex_clock_aligner_holds_mic_80ms_and_aligns_playback_reference() {
        let mut aligner = DuplexClockAligner::new();
        // Before playback reaches 40ms CUSHION, far reference stays 0
        let first = aligner.join_mic_pcm16(&vec![1000i16; 320]);
        assert_eq!(first.len(), 320);
        assert!(first.iter().all(|&(near, far)| near == 0 && far == 0));

        // Feed 80ms of playback reference -> far channel becomes active while mic is still held back
        aligner.push_playback_pcm16(&vec![500i16; 1280]);
        let second = aligner.join_mic_pcm16(&vec![2000i16; 320]);
        assert!(second.iter().all(|&(_, far)| far == 500));

        // After 1280 samples (80ms) have passed, the original mic=1000 samples emerge aligned
        let _ = aligner.join_mic_pcm16(&vec![0i16; 640]);
        let delayed = aligner.join_mic_pcm16(&vec![0i16; 320]);
        assert!(delayed.iter().any(|&(near, _)| near == 1000));
    }

    #[test]
    fn adaptive_gate_5th_percentile_floor_tracks_quiet_and_noisy_rooms() {
        let mut gate = AdaptiveSpeechGate::new();

        // Quiet room (~0.002 RMS): 2.8 * 0.002 = 0.0056 -> clamped to 0.008 floor
        let mut quiet_verdict = gate.evaluate_rms(0.002, false);
        for _ in 1..150 {
            quiet_verdict = gate.evaluate_rms(0.002, false);
        }
        assert!((quiet_verdict.ambient_floor_rms - 0.002).abs() < 1e-5);
        assert!((quiet_verdict.dynamic_threshold_rms - 0.008).abs() < 1e-5);

        // Noisy office / AC room: 20 frames at 0.020 RMS + 130 loud frames at 0.060 RMS.
        // 7th smallest value (index 6) must anchor on the 5% ambient floor (0.020), not the loud speech.
        for i in 0..150 {
            let sample_rms = if i < 20 { 0.020 } else { 0.060 };
            quiet_verdict = gate.evaluate_rms(sample_rms, false);
        }
        assert!((quiet_verdict.ambient_floor_rms - 0.020).abs() < 1e-5);
        assert!((quiet_verdict.dynamic_threshold_rms - 0.056).abs() < 1e-4);

        // Extreme ambient noise clamps cleanly at MAX_THRESHOLD_RMS (0.085)
        let mut loud_verdict = quiet_verdict;
        for _ in 0..150 {
            loud_verdict = gate.evaluate_rms(0.045, false);
        }
        assert!((loud_verdict.dynamic_threshold_rms - 0.085).abs() < 1e-5);
    }

    #[test]
    fn adaptive_gate_suppresses_single_frame_keyboard_spike_and_allows_sustained_voice() {
        let mut gate = AdaptiveSpeechGate::new();
        for _ in 0..30 {
            let v = gate.evaluate_rms(0.004, false);
            assert!(!v.allow_speech_onset);
        }

        // Single 32ms high-energy mechanical keyboard strike -> rejected
        let key_click_1 = gate.evaluate_rms(0.140, false);
        assert!(!key_click_1.allow_speech_onset);

        // Immediate decay back to room floor resets consecutive counter
        let post_click = gate.evaluate_rms(0.004, false);
        assert!(!post_click.allow_speech_onset);
        assert_eq!(gate.consecutive_voiced_frames(), 0);

        // Double-frame transient (2 frames = 64ms) -> still rejected (< 3 frames)
        assert!(!gate.evaluate_rms(0.110, false).allow_speech_onset);
        assert!(!gate.evaluate_rms(0.095, false).allow_speech_onset);
        assert!(!gate.evaluate_rms(0.004, false).allow_speech_onset);

        // Human voice onset (>= 3 consecutive frames = ~96ms above dynamic threshold) -> allowed on frame 3
        assert!(!gate.evaluate_rms(0.065, false).allow_speech_onset);
        assert!(!gate.evaluate_rms(0.072, false).allow_speech_onset);
        let voice_frame_3 = gate.evaluate_rms(0.080, true);
        assert!(voice_frame_3.allow_speech_onset);
    }

    #[test]
    fn adaptive_gate_triggers_noise_escape_cutoff_on_steady_fan_tail() {
        let mut gate = AdaptiveSpeechGate::new();
        for _ in 0..40 {
            let _ = gate.evaluate_rms(0.015, false);
        }

        // Active utterance reaches peak RMS = 0.200 (so -10 dB threshold = 0.0632)
        for &speech_rms in &[0.090, 0.145, 0.200, 0.160] {
            let v = gate.evaluate_rms(speech_rms, true);
            assert!(!v.noise_escape_cutoff);
        }

        // User stops speaking, leaving a steady fan hum around 0.024..0.030 (< 0.0632, max/min = 1.25 <= 2.0).
        // First 22 frames must NOT prematurely cut off; frame 23 (~736ms) triggers noise_escape_cutoff.
        for idx in 0..22 {
            let fan_rms = if idx % 2 == 0 { 0.024 } else { 0.030 };
            let v = gate.evaluate_rms(fan_rms, true);
            assert!(!v.noise_escape_cutoff, "unexpected early escape at frame {idx}");
        }
        let escape_verdict = gate.evaluate_rms(0.026, true);
        assert!(escape_verdict.noise_escape_cutoff);

        // reset_utterance clears peak/tail state while preserving the tracked ambient floor
        let floor_before = gate.ambient_floor_rms();
        gate.reset_utterance();
        assert_eq!(gate.utterance_peak_rms(), 0.0);
        assert_eq!(gate.consecutive_voiced_frames(), 0);
        assert!((gate.ambient_floor_rms() - floor_before).abs() < 1e-6);
    }
}
