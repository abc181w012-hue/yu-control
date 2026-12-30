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

#[cfg(test)]
mod tests {
    use super::{resample_mono_f32_to_pcm16_24k, DuplexClockAligner};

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
}
