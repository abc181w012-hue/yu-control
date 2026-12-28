use std::os::windows::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use tokio::sync::mpsc;
use windows::Win32::Media::Audio::Endpoints::IAudioMeterInformation;
use windows::Win32::Media::Audio::{
    eMultimedia, eRender, IMMDeviceEnumerator, MMDeviceEnumerator,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_ALL, COINIT_APARTMENTTHREADED,
};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const TARGET_MIC_RATE: u32 = 24_000;

pub struct TtsSpeaker {
    pub enabled: AtomicBool,
    pub busy: Arc<AtomicBool>,
    child: Mutex<Option<Child>>,
}

impl TtsSpeaker {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled: AtomicBool::new(enabled),
            busy: Arc::new(AtomicBool::new(false)),
            child: Mutex::new(None),
        }
    }

    pub fn stop(&self) {
        self.busy.store(false, Ordering::Relaxed);
        let mut guard = self.child.lock().unwrap();
        if let Some(mut ch) = guard.take() {
            let _ = ch.kill();
            let _ = ch.wait();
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
        self.stop();

        let script = "Add-Type -AssemblyName System.Speech\n\
            $b64=$env:YUCONTROL_TTS_B64\n\
            $t=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b64))\n\
            $s=New-Object System.Speech.Synthesis.SpeechSynthesizer\n\
            $s.Rate=1\n\
            $s.Speak($t)\n\
            $s.Dispose()\n";
        let utf16_bytes: Vec<u8> = script
            .encode_utf16()
            .flat_map(|u| u.to_le_bytes())
            .collect();
        let encoded_cmd = B64.encode(&utf16_bytes);
        let text_b64 = B64.encode(clean.as_bytes());

        let Ok(spawned) = Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
                &encoded_cmd,
            ])
            .env("YUCONTROL_TTS_B64", text_b64)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
        else {
            return;
        };

        let pid = spawned.id();
        self.busy.store(true, Ordering::Relaxed);
        *self.child.lock().unwrap() = Some(spawned);

        let busy_ref = self.busy.clone();
        let child_slot_ptr = self as *const Self as usize;
        thread::Builder::new()
            .name("yu-tts-wait".into())
            .spawn(move || {
                // Poll safely without holding the mutex while the process speaks
                loop {
                    thread::sleep(Duration::from_millis(80));
                    let this = unsafe { &*(child_slot_ptr as *const TtsSpeaker) };
                    let mut guard = this.child.lock().unwrap();
                    match guard.as_mut() {
                        Some(ch) if ch.id() == pid => {
                            if let Ok(Some(_)) = ch.try_wait() {
                                *guard = None;
                                busy_ref.store(false, Ordering::Relaxed);
                                break;
                            }
                        }
                        _ => break,
                    }
                }
            })
            .ok();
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

#[cfg(test)]
mod tests {
    use super::resample_mono_f32_to_pcm16_24k;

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
}
