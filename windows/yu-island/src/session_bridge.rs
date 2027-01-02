use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tauri::{AppHandle, Emitter};
use tokio::sync::{mpsc, oneshot};

use crate::audio_io::{
    spawn_speaker_peak_monitor, spawn_wasapi_mic_worker, AdaptiveSpeechGate, MicChunk, TtsSpeaker,
};
use crate::brain_supervisor::BrainSupervisor;
use crate::dpapi_store::{load_local_settings, save_local_settings};
use crate::dxgi_capture::{
    capture_screen_shared, compute_grid_diff, compute_local_region_diff, GRID_H, GRID_W,
};
use crate::llm_client::DirectLlmConfig;
use crate::ort_engine::{
    resample_pcm24k_bytes_to_16k_i16, RustSenseVoiceAsr, RustSileroVad,
};
use crate::rust_brain::{
    is_noise_transcript, is_revoke_utterance, run_standalone_rust_partial_goal,
    stable_common_prefix,
};
use crate::win32_island::{foreground_window_hwnd, foreground_window_title};
use crate::win_input::{
    current_input_state, release_all_inputs_and_verify, safe_initialize_input_state, FrameMapping,
    InputState,
};
use crate::win_uia::capture_foreground_uia_anchors;
use crate::winrt_ocr::{
    extract_som_markers_from_bgra, find_marker_by_text, snap_point_to_marker, OcrMarker,
};

#[allow(dead_code)]
pub const STALE_CLICK_MAX_AGE_MS: u64 = 4500;
#[allow(dead_code)]
pub const OCR_SNAP_MAX_DIST_PX: f64 = 22.0;
#[allow(dead_code)]
pub const LOCAL_REGION_HALF_W_PX: f64 = 60.0;
#[allow(dead_code)]
pub const LOCAL_REGION_HALF_H_PX: f64 = 40.0;
#[allow(dead_code)]
pub const LOCAL_REGION_CHANGED_THRESHOLD: f64 = 0.15;

pub fn log_rust_brain_event(data_dir: &std::path::Path, msg: &str) {
    append_rust_voice_log(data_dir, msg);
}

fn append_rust_voice_log(data_dir: &std::path::Path, msg: &str) {
    use std::io::Write;
    let log_dir = data_dir.join("logs");
    let _ = std::fs::create_dir_all(&log_dir);
    let path = log_dir.join("rust_voice.log");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _ = writeln!(f, "[{ts}] {msg}");
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct FrameSnapshotMeta {
    pub seq: u32,
    pub mapping: FrameMapping,
    pub fg_hwnd: isize,
    pub captured_at: Instant,
    pub gray_grid: Option<[i16; GRID_W * GRID_H]>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct OcrAnchorCache {
    pub seq: u32,
    pub fg_hwnd: isize,
    pub frame_w: u32,
    pub frame_h: u32,
    pub markers: Vec<OcrMarker>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct OcrRewriteOutcome {
    pub line: String,
    pub target_xy: Option<(f64, f64)>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEntry {
    pub task_id: String,
    pub title: String,
    pub state: String,
    pub outcome: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct IslandSnapshot {
    pub connected: bool,
    pub session_id: String,
    pub phase: String,
    pub status_label: String,
    pub live_mic: bool,
    pub tts_enabled: bool,
    pub interaction_mode: String,
    pub confirm_high_risk: bool,
    pub transcript: String,
    pub transcript_final: bool,
    pub bubble_text: String,
    pub active_task: String,
    pub tasks: Vec<TaskEntry>,
    pub is_admin: bool,
    pub capture_stealth: bool,
    pub capture_backend: String,
    pub show_hud: bool,
    pub hud_uia_count: usize,
    pub hud_ocr_count: usize,
    pub hud_perc_ms: f32,
    pub hud_jepa_label: String,
    pub screen_w: i32,
    pub screen_h: i32,
}

pub struct CaptureConfigState {
    pub mode: String,
    pub display: u32,
    pub max_edge: u32,
    pub jpeg_quality: u8,
}

pub struct SessionBridge {
    pub supervisor: Arc<BrainSupervisor>,
    pub snapshot: Mutex<IslandSnapshot>,
    pub capture_cfg: Mutex<CaptureConfigState>,
    pub latest_mapping: Mutex<Option<FrameMapping>>,
    pub frame_history: Mutex<VecDeque<FrameSnapshotMeta>>,
    pub latest_frame_seq: AtomicU32,
    pub latest_ocr: Mutex<OcrAnchorCache>,
    pub live_mic_atomic: Arc<AtomicBool>,
    pub task_busy_atomic: Arc<AtomicBool>,
    pub tts: Arc<TtsSpeaker>,
    pub stop_workers: Arc<AtomicBool>,
    fresh_req_tx: Mutex<Option<std::sync::mpsc::Sender<String>>>,
    pending_confirms: Mutex<HashMap<String, oneshot::Sender<bool>>>,
    confirm_seq: AtomicU64,
}

impl SessionBridge {
    pub fn new(
        supervisor: Arc<BrainSupervisor>,
        is_admin: bool,
        screen_w: i32,
        screen_h: i32,
    ) -> Self {
        let saved = load_local_settings(&supervisor.data_dir);
        let tts_init = saved
            .get("tts_enabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let stealth_init = saved
            .get("capture_stealth")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let cap_mode_init = saved
            .get("capture_mode")
            .and_then(Value::as_str)
            .unwrap_or("primary")
            .to_string();
        let cap_disp_init = saved
            .get("capture_display")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let mode_init = match saved
            .get("interaction_mode")
            .and_then(Value::as_str)
            .unwrap_or("drive")
        {
            "guide" => "guide",
            "watch" => "watch",
            _ => "drive",
        }
        .to_string();

        let confirm_init = saved
            .get("confirm_high_risk")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let hud_init = saved
            .get("show_hud")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let jepa_probe = crate::ort_engine::RustLatentPredictor::new(None, 0.03);
        let jepa_label_init = jepa_probe.active_backend_label().to_string();

        let snap = IslandSnapshot {
            connected: true,
            session_id: "yu_native_v1".into(),
            phase: "idle".into(),
            status_label: "LISTENING".into(),
            live_mic: true,
            tts_enabled: tts_init,
            interaction_mode: mode_init,
            confirm_high_risk: confirm_init,
            transcript: String::new(),
            transcript_final: false,
            bubble_text: String::new(),
            active_task: String::new(),
            tasks: Vec::new(),
            is_admin,
            capture_stealth: stealth_init,
            capture_backend: "dxgi".into(),
            show_hud: hud_init,
            hud_uia_count: 0,
            hud_ocr_count: 0,
            hud_perc_ms: 0.0,
            hud_jepa_label: jepa_label_init,
            screen_w,
            screen_h,
        };

        Self {
            supervisor,
            snapshot: Mutex::new(snap),
            capture_cfg: Mutex::new(CaptureConfigState {
                mode: cap_mode_init,
                display: cap_disp_init,
                max_edge: 1280,
                jpeg_quality: 62,
            }),
            latest_mapping: Mutex::new(None),
            frame_history: Mutex::new(VecDeque::with_capacity(24)),
            latest_frame_seq: AtomicU32::new(0),
            latest_ocr: Mutex::new(OcrAnchorCache::default()),
            live_mic_atomic: Arc::new(AtomicBool::new(true)),
            task_busy_atomic: Arc::new(AtomicBool::new(false)),
            tts: Arc::new(TtsSpeaker::new(tts_init)),
            stop_workers: Arc::new(AtomicBool::new(false)),
            fresh_req_tx: Mutex::new(None),
            pending_confirms: Mutex::new(HashMap::new()),
            confirm_seq: AtomicU64::new(1),
        }
    }

    pub fn current_snapshot(&self) -> IslandSnapshot {
        self.snapshot.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn record_captured_frame(
        &self,
        seq: u32,
        mapping: FrameMapping,
        gray_grid: Option<[i16; GRID_W * GRID_H]>,
    ) -> FrameSnapshotMeta {
        let meta = FrameSnapshotMeta {
            seq,
            mapping,
            fg_hwnd: foreground_window_hwnd(),
            captured_at: Instant::now(),
            gray_grid,
        };
        *self.latest_mapping.lock().unwrap_or_else(|e| e.into_inner()) = Some(mapping);
        self.latest_frame_seq.store(seq, Ordering::Release);
        let _ = crate::win_input::confirm_reobserved(u64::from(seq));
        let mut hist = self.frame_history.lock().unwrap_or_else(|e| e.into_inner());
        if hist.len() >= 24 {
            hist.pop_front();
        }
        hist.push_back(meta);
        meta
    }

    pub fn native_brain_config_json(&self) -> Value {
        let saved = load_local_settings(&self.supervisor.data_dir);
        let base_url = saved
            .get("url")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
            .unwrap_or_else(|| "https://api.deepseek.com/v1".into());
        let model = saved
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .or_else(|| std::env::var("SKYDIVE_MODEL").ok())
            .unwrap_or_else(|| "deepseek-chat".into());
        let has_key = saved
            .get("token")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
            || std::env::var("OPENAI_API_KEY")
                .ok()
                .is_some_and(|s| !s.trim().is_empty());
        let asr_mode = saved
            .get("asr_mode")
            .and_then(Value::as_str)
            .unwrap_or("sensevoice")
            .to_string();
        let asr_lang = saved
            .get("asr_language")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let cap_mode = self
            .capture_cfg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mode
            .clone();

        json!({
            "ok": true,
            "engine": "pure_rust_v1",
            "llm": {
                "base_url": base_url,
                "model": model,
                "has_api_key": has_key,
            },
            "asr": {
                "mode": asr_mode,
                "language": asr_lang,
                "aispeech_loaded": false,
            },
            "capture": {
                "mode": cap_mode,
            }
        })
    }

    pub fn record_task_started(&self, app: &AppHandle, task_id: &str, title: &str) {
        self.task_busy_atomic.store(true, Ordering::Relaxed);
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.phase = "working".into();
            snap.status_label = "RUST_AGENT".into();
            snap.active_task = title.to_string();
            snap.tasks.retain(|t| t.task_id != task_id);
            snap.tasks.insert(
                0,
                TaskEntry {
                    task_id: task_id.to_string(),
                    title: title.chars().take(120).collect(),
                    state: "active".into(),
                    outcome: String::new(),
                    note: String::new(),
                },
            );
            snap.tasks.truncate(16);
        }
        emit_snapshot(app, self);
    }

    pub fn record_task_finished(&self, app: &AppHandle, task_id: &str, ok: bool, note: &str) {
        self.task_busy_atomic.store(false, Ordering::Relaxed);
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(t) = snap.tasks.iter_mut().find(|t| t.task_id == task_id) {
                t.state = if ok { "done".into() } else { "failed".into() };
                t.outcome = if ok { "completed".into() } else { "stopped".into() };
                t.note = note.chars().take(140).collect();
            }
            snap.active_task.clear();
            snap.phase = if snap.live_mic { "idle".into() } else { "paused".into() };
            snap.status_label = if snap.live_mic { "LISTENING".into() } else { "PAUSED".into() };
        }
        emit_snapshot(app, self);
    }

    pub async fn request_high_risk_confirm(
        &self,
        app: &AppHandle,
        title: &str,
        detail: &str,
        command: &str,
        timeout_secs: u64,
    ) -> bool {
        let seq = self.confirm_seq.fetch_add(1, Ordering::Relaxed);
        let confirm_id = format!("cfm_rust_{seq}");
        let (tx, rx) = oneshot::channel::<bool>();
        self.pending_confirms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(confirm_id.clone(), tx);

        let secs = timeout_secs.clamp(5, 60);
        let _ = app.emit_to(
            "island",
            "island://confirm-request",
            json!({
                "confirm_id": confirm_id,
                "title": title,
                "detail": detail,
                "command": command,
                "timeout_secs": secs,
            }),
        );

        let approved = tokio::time::timeout(Duration::from_secs(secs), rx)
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or(false);

        self.pending_confirms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&confirm_id);
        let _ = app.emit_to("island", "island://confirm-clear", json!({}));
        approved
    }

    pub fn set_live_mic(&self, enabled: bool) -> Result<(), String> {
        self.live_mic_atomic.store(enabled, Ordering::Relaxed);
        if !enabled {
            self.tts.stop();
        }
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.live_mic = enabled;
            if !enabled && (snap.phase == "idle" || snap.phase == "hearing") {
                snap.phase = "paused".into();
                snap.status_label = "PAUSED".into();
            } else if enabled && snap.phase == "paused" {
                snap.phase = "idle".into();
                snap.status_label = "LISTENING".into();
            }
        }
        Ok(())
    }

    pub fn set_tts_enabled(&self, enabled: bool) {
        self.tts.enabled.store(enabled, Ordering::Relaxed);
        if !enabled {
            self.tts.stop();
        }
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.tts_enabled = enabled;
        }
        let mut patch = Map::new();
        patch.insert("tts_enabled".into(), Value::Bool(enabled));
        let _ = save_local_settings(&self.supervisor.data_dir, &patch);
    }

    pub fn set_interaction_mode(&self, mode: &str) -> String {
        let normalized = match mode.trim().to_ascii_lowercase().as_str() {
            "guide" => "guide",
            "watch" => "watch",
            _ => "drive",
        };
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.interaction_mode = normalized.to_string();
        }
        let mut patch = Map::new();
        patch.insert(
            "interaction_mode".into(),
            Value::String(normalized.to_string()),
        );
        let _ = save_local_settings(&self.supervisor.data_dir, &patch);
        normalized.to_string()
    }

    pub fn set_confirm_high_risk(&self, enabled: bool) -> bool {
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.confirm_high_risk = enabled;
        }
        let mut patch = Map::new();
        patch.insert("confirm_high_risk".into(), Value::Bool(enabled));
        let _ = save_local_settings(&self.supervisor.data_dir, &patch);
        enabled
    }

    pub fn set_show_hud(&self, enabled: bool) -> bool {
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.show_hud = enabled;
        }
        let mut patch = Map::new();
        patch.insert("show_hud".into(), Value::Bool(enabled));
        let _ = save_local_settings(&self.supervisor.data_dir, &patch);
        enabled
    }

    pub fn resolve_confirm(&self, confirm_id: &str, approved: bool) -> bool {
        let sender = self.pending_confirms.lock().unwrap_or_else(|e| e.into_inner()).remove(confirm_id);
        if let Some(tx) = sender {
            let _ = tx.send(approved);
            true
        } else {
            false
        }
    }

    pub fn reject_all_pending_confirms(&self) {
        let mut guard = self.pending_confirms.lock().unwrap_or_else(|e| e.into_inner());
        for (_, tx) in guard.drain() {
            let _ = tx.send(false);
        }
    }

    pub fn stop_active(&self) -> Result<(), String> {
        let _ = crate::rust_brain::global_revision_controller().cancel_active_task();
        if let Ok(mut sched) = crate::governance::global_priority_scheduler().lock() {
            let st = format!("{:?}", current_input_state());
            let _ = sched.trigger_p0_cancel("user_stop", "", "", &st);
        }
        let _ = release_all_inputs_and_verify();
        self.reject_all_pending_confirms();
        self.tts.stop();
        self.task_busy_atomic.store(false, Ordering::Relaxed);
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.active_task.clear();
            snap.phase = if snap.live_mic { "idle".into() } else { "paused".into() };
            snap.status_label = if snap.live_mic { "LISTENING".into() } else { "PAUSED".into() };
        }
        Ok(())
    }

}

pub fn spawn_session_worker(app: AppHandle, bridge: Arc<SessionBridge>, dry_run: bool) {
    // 1. Start WASAPI 24kHz live microphone + CoreAudio speaker echo gate worker
    let spk_peak = spawn_speaker_peak_monitor(bridge.stop_workers.clone());
    let (mic_tx, mut mic_rx) = mpsc::unbounded_channel::<MicChunk>();
    let app_lvl = app.clone();
    let lvl_cb = Arc::new(move |lvl: f32| {
        let _ = app_lvl.emit_to("island", "island://mic-level", json!({ "level": lvl }));
    });
    spawn_wasapi_mic_worker(
        bridge.live_mic_atomic.clone(),
        bridge.tts.busy.clone(),
        spk_peak,
        bridge.stop_workers.clone(),
        mic_tx,
        lvl_cb,
    );

    // 1b. Standalone Rust offline voice pipeline (decoupled VAD thread + SenseVoice pseudo-streaming ASR thread)
    enum OfflineAsrJob {
        Partial {
            gen: u64,
            pcm: Vec<i16>,
        },
        Final {
            gen: u64,
            pcm: Vec<i16>,
            speech_end_at: Instant,
            utterance_ms: u64,
        },
    }

    let (offline_aud_tx, offline_aud_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(64);
    let (asr_job_tx, asr_job_rx) = std::sync::mpsc::sync_channel::<OfflineAsrJob>(4);

    // Worker A: Dedicated SenseVoice ONNX + stable-prefix speculative scheduler (never blocks mic capture)
    {
        let app_asr = app.clone();
        let bridge_asr = bridge.clone();
        thread::Builder::new()
            .name("yu-rust-asr".into())
            .spawn(move || {
                let mut asr: Option<RustSenseVoiceAsr> = None;
                let mut active_gen: u64 = 0;
                let mut prev_partial = String::new();
                let mut last_dispatched_prefix = String::new();
                let executed_in_utt: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
                let first_action_at: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
                let partial_busy = Arc::new(AtomicBool::new(false));
                let pending_prefix: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
                let mut cancel_flag = Arc::new(AtomicBool::new(false));

                while let Ok(job) = asr_job_rx.recv() {
                    if bridge_asr.stop_workers.load(Ordering::Relaxed) {
                        break;
                    }
                    if asr.is_none() {
                        asr = Some(RustSenseVoiceAsr::new(None, None));
                    }
                    let Some(engine) = asr.as_mut() else {
                        continue;
                    };

                    match job {
                        OfflineAsrJob::Partial { gen, pcm } => {
                            if gen != active_gen {
                                active_gen = gen;
                                prev_partial.clear();
                                last_dispatched_prefix.clear();
                                executed_in_utt.lock().unwrap_or_else(|e| e.into_inner()).clear();
                                *first_action_at.lock().unwrap_or_else(|e| e.into_inner()) = None;
                                *pending_prefix.lock().unwrap_or_else(|e| e.into_inner()) = None;
                                cancel_flag = Arc::new(AtomicBool::new(false));
                            }
                            let Ok(raw_text) = engine.transcribe_pcm16(&pcm) else {
                                continue;
                            };
                            let clean = raw_text.trim().to_string();
                            if clean.is_empty() || is_noise_transcript(&clean) {
                                continue;
                            }
                            {
                                let mut snap = bridge_asr.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                                snap.transcript = clean.clone();
                                snap.transcript_final = false;
                            }
                            emit_snapshot(&app_asr, &bridge_asr);

                            if is_revoke_utterance(&clean) {
                                cancel_flag.store(true, Ordering::Relaxed);
                                *pending_prefix.lock().unwrap_or_else(|e| e.into_inner()) = None;
                                let _ = app_asr.emit_to(
                                    "island",
                                    "island://bubble",
                                    json!({ "text": "已按口令取消当前动作", "kind": "reply" }),
                                );
                                continue;
                            }

                            let stable = stable_common_prefix(&prev_partial, &clean);
                            prev_partial = clean;
                            if stable.chars().count() < 4 || stable == last_dispatched_prefix {
                                continue;
                            }

                            if partial_busy.load(Ordering::Relaxed) {
                                // Never cancel an in-flight partial request just because the sentence grew.
                                *pending_prefix.lock().unwrap_or_else(|e| e.into_inner()) = Some(stable);
                                continue;
                            }

                            let settings = load_local_settings(&bridge_asr.supervisor.data_dir);
                            let Some(llm_cfg) = DirectLlmConfig::from_settings(&settings) else {
                                continue;
                            };
                            last_dispatched_prefix = stable.clone();
                            partial_busy.store(true, Ordering::Relaxed);

                            let app_run = app_asr.clone();
                            let br_run = bridge_asr.clone();
                            let exec_ref = executed_in_utt.clone();
                            let first_ref = first_action_at.clone();
                            let busy_ref = partial_busy.clone();
                            let pend_ref = pending_prefix.clone();
                            let cancel_ref = cancel_flag.clone();
                            tauri::async_runtime::spawn(async move {
                                let mut next_prefix = Some(stable);
                                while let Some(pref) = next_prefix {
                                    if cancel_ref.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    let already = exec_ref.lock().unwrap_or_else(|e| e.into_inner()).clone();
                                    if let Ok(ran) = run_standalone_rust_partial_goal(
                                        app_run.clone(),
                                        br_run.clone(),
                                        llm_cfg.clone(),
                                        pref,
                                        already,
                                        cancel_ref.clone(),
                                    )
                                    .await
                                    {
                                        if !ran.is_empty() {
                                            {
                                                let mut f = first_ref.lock().unwrap_or_else(|e| e.into_inner());
                                                if f.is_none() {
                                                    *f = Some(Instant::now());
                                                }
                                            }
                                            exec_ref.lock().unwrap_or_else(|e| e.into_inner()).extend(ran);
                                        }
                                    }
                                    next_prefix = pend_ref.lock().unwrap_or_else(|e| e.into_inner()).take();
                                }
                                busy_ref.store(false, Ordering::Relaxed);
                            });
                        }
                        OfflineAsrJob::Final {
                            gen,
                            pcm,
                            speech_end_at,
                            utterance_ms,
                        } => {
                            let same_utt = gen == active_gen;
                            let prior = if same_utt {
                                executed_in_utt.lock().unwrap_or_else(|e| e.into_inner()).clone()
                            } else {
                                Vec::new()
                            };
                            if same_utt {
                                if let Some(t_first) = *first_action_at.lock().unwrap_or_else(|e| e.into_inner()) {
                                    let lead_ms = speech_end_at
                                        .saturating_duration_since(t_first)
                                        .as_millis();
                                    eprintln!(
                                        "[RUST-SPEECH-OVERLAP] first_action_before_speech_end lead=+{lead_ms}ms (utterance={utterance_ms}ms)"
                                    );
                                }
                            }

                            let asr_t0 = Instant::now();
                            let raw_text = match engine.transcribe_pcm16(&pcm) {
                                Ok(t) => t,
                                Err(e) => {
                                    append_rust_voice_log(
                                        &bridge_asr.supervisor.data_dir,
                                        &format!("ASR_ERR samples={} err={e}", pcm.len()),
                                    );
                                    continue;
                                }
                            };
                            let asr_ms = asr_t0.elapsed().as_millis();
                            let clean = raw_text.trim().to_string();
                            append_rust_voice_log(
                                &bridge_asr.supervisor.data_dir,
                                &format!("ASR_FINAL asr_ms={asr_ms} utt_ms={utterance_ms} text={clean:?}"),
                            );
                            if clean.is_empty() || is_noise_transcript(&clean) {
                                if !clean.is_empty() {
                                    append_rust_voice_log(
                                        &bridge_asr.supervisor.data_dir,
                                        &format!("IGNORED_NOISE text={clean:?}"),
                                    );
                                }
                                continue;
                            }
                            {
                                let mut snap = bridge_asr.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                                snap.transcript = clean.clone();
                                snap.transcript_final = true;
                            }
                            emit_snapshot(&app_asr, &bridge_asr);

                            if is_revoke_utterance(&clean) {
                                cancel_flag.store(true, Ordering::Relaxed);
                                continue;
                            }

                            let settings = load_local_settings(&bridge_asr.supervisor.data_dir);
                            let llm_cfg_opt = DirectLlmConfig::from_settings(&settings);
                            let app_run = app_asr.clone();
                            let br_run = bridge_asr.clone();
                            let clean_log = clean.clone();
                            append_rust_voice_log(
                                &bridge_asr.supervisor.data_dir,
                                &format!("DISPATCH_PURE_RUST has_llm={} text={clean_log:?}", llm_cfg_opt.is_some()),
                            );
                            tauri::async_runtime::spawn(async move {
                                let t0 = Instant::now();
                                let res = crate::rust_brain::run_native_rust_goal_with_prior(
                                    app_run.clone(),
                                    br_run.clone(),
                                    llm_cfg_opt,
                                    clean.clone(),
                                    prior,
                                )
                                .await;
                                match res {
                                    Ok(()) => {
                                        append_rust_voice_log(
                                            &br_run.supervisor.data_dir,
                                            &format!("RUST_DONE elapsed_ms={} text={clean_log:?}", t0.elapsed().as_millis()),
                                        );
                                    }
                                    Err(err) => {
                                        append_rust_voice_log(
                                            &br_run.supervisor.data_dir,
                                            &format!("RUST_ERR elapsed_ms={} err={err}", t0.elapsed().as_millis()),
                                        );
                                        let _ = app_run.emit_to(
                                            "island",
                                            "island://bubble",
                                            json!({ "text": err, "kind": "error" }),
                                        );
                                    }
                                }
                            });
                        }
                    }
                }
            })
            .expect("failed to spawn offline Rust ASR worker thread");
    }

    // Worker B: Lightweight WASAPI -> Silero VAD framing thread (emits partial slices at >=300ms every 250ms)
    {
        let app_v = app.clone();
        let bridge_v = bridge.clone();
        let asr_tx = asr_job_tx.clone();
        thread::Builder::new()
            .name("yu-rust-voice".into())
            .spawn(move || {
                let mut vad = RustSileroVad::new(None, 0.38);
                let mut speech_gate = AdaptiveSpeechGate::new();
                let mut pre_roll: VecDeque<Vec<i16>> = VecDeque::with_capacity(4);
                let mut onset_streak: usize = 0;
                let mut pending_16k: Vec<i16> = Vec::new();
                let mut utterance: Vec<i16> = Vec::new();
                let mut in_speech = false;
                let mut silence_frames = 0usize;
                let mut utt_gen: u64 = 0;
                let mut last_partial_tick = Instant::now();
                let mut logged_first_pcm = false;
                const PARTIAL_WINDOW_SAMPLES: usize = 16000 * 8;

                while let Ok(pcm24k) = offline_aud_rx.recv() {
                    if bridge_v.stop_workers.load(Ordering::Relaxed) {
                        break;
                    }
                    if !logged_first_pcm {
                        logged_first_pcm = true;
                        append_rust_voice_log(
                            &bridge_v.supervisor.data_dir,
                            &format!("VOICE_WORKER_FIRST_PCM bytes={}", pcm24k.len()),
                        );
                    }
                    let samples = resample_pcm24k_bytes_to_16k_i16(&pcm24k);
                    pending_16k.extend_from_slice(&samples);

                    while pending_16k.len() >= 512 {
                        let frame: Vec<i16> = pending_16k.drain(..512).collect();
                        let frame_rms = AdaptiveSpeechGate::compute_limited_rms_i16(&frame);
                        let gate_verdict = speech_gate.evaluate_rms(frame_rms, in_speech);
                        let vad_speech = vad.is_speech(&frame);
                        let speech = if in_speech {
                            vad_speech && !gate_verdict.noise_escape_cutoff
                        } else {
                            if vad_speech {
                                onset_streak += 1;
                            } else {
                                onset_streak = 0;
                            }
                            // 2 consecutive Silero neural VAD frames (~64ms) rejects single-frame keyboard clicks
                            // without blocking quiet/distant speech on low-gain desktop microphones.
                            onset_streak >= 2
                        };
                        if !in_speech && !speech {
                            pre_roll.push_back(frame);
                            while pre_roll.len() > 3 {
                                pre_roll.pop_front();
                            }
                            continue;
                        }
                        if speech {
                            if !in_speech {
                                in_speech = true;
                                onset_streak = 0;
                                silence_frames = 0;
                                utt_gen += 1;
                                utterance.clear();
                                while let Some(pr) = pre_roll.pop_front() {
                                    utterance.extend_from_slice(&pr);
                                }
                                last_partial_tick = Instant::now();
                                {
                                    let mut snap = bridge_v.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                                    snap.phase = "hearing".into();
                                    snap.status_label = "HEARING".into();
                                }
                                emit_snapshot(&app_v, &bridge_v);
                            }
                            utterance.extend_from_slice(&frame);
                            // Pseudo-streaming: once voiced >= 300ms (4800 samples), emit a <=8s slice every 250ms
                            if utterance.len() >= 4800
                                && last_partial_tick.elapsed() >= Duration::from_millis(250)
                            {
                                let start = utterance.len().saturating_sub(PARTIAL_WINDOW_SAMPLES);
                                let _ = asr_tx.try_send(OfflineAsrJob::Partial {
                                    gen: utt_gen,
                                    pcm: utterance[start..].to_vec(),
                                });
                                last_partial_tick = Instant::now();
                            }
                        } else if in_speech {
                            utterance.extend_from_slice(&frame);
                            silence_frames += 1;
                            // Dynamic VAD silence cutoff: 480ms (15 frames) for short commands, 576ms (18 frames) for longer speech, or immediate Noise Escape
                            let silence_limit = if utterance.len() <= 16000 * 3 { 15 } else { 18 };
                            if gate_verdict.noise_escape_cutoff
                                || silence_frames >= silence_limit
                                || utterance.len() >= 16000 * 12
                            {
                                in_speech = false;
                                silence_frames = 0;
                                vad.reset();
                                speech_gate.reset_utterance();
                                pre_roll.clear();
                                let audio = std::mem::take(&mut utterance);
                                if audio.len() >= 4800 {
                                    let utt_ms = (audio.len() as u64 * 1000) / 16000;
                                    let _ = asr_tx.send(OfflineAsrJob::Final {
                                        gen: utt_gen,
                                        pcm: audio,
                                        speech_end_at: Instant::now(),
                                        utterance_ms: utt_ms,
                                    });
                                }
                            }
                        }
                    }
                }
            })
            .expect("failed to spawn offline Rust voice thread");
    }

    let bridge_mic = bridge.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(chunk) = mic_rx.recv().await {
            if !bridge_mic.live_mic_atomic.load(Ordering::Relaxed) {
                continue;
            }
            let _ = offline_aud_tx.try_send(chunk.pcm24k);
        }
    });

    // 2. Start dedicated DXGI Desktop Duplication (GDI fallback) HUD perception worker
    let (fresh_tx, fresh_rx) = std::sync::mpsc::channel::<String>();
    *bridge.fresh_req_tx.lock().unwrap_or_else(|e| e.into_inner()) = Some(fresh_tx);
    spawn_dxgi_stream_thread(app.clone(), bridge.clone(), fresh_rx);

    // 3. Pure-Rust zero-Python native session initialization (<1ms startup, 0 external processes)
    let _ = safe_initialize_input_state();
    {
        let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
        snap.connected = true;
        snap.session_id = "yu_native_v1".into();
        if dry_run {
            snap.interaction_mode = "guide".into();
        }
        snap.phase = if snap.live_mic { "idle".into() } else { "paused".into() };
        snap.status_label = if snap.live_mic { "LISTENING".into() } else { "PAUSED".into() };
    }
    emit_snapshot(&app, &bridge);
}

fn spawn_dxgi_stream_thread(
    app: AppHandle,
    bridge: Arc<SessionBridge>,
    fresh_rx: std::sync::mpsc::Receiver<String>,
) {
    thread::Builder::new()
        .name("yu-dxgi-hud".into())
        .spawn(move || {
            let mut prev_grid: Option<[i16; GRID_W * GRID_H]> = None;
            let mut seq: u32 = 0;
            let mut last_ocr_hwnd: isize = 0;
            let mut last_ocr_at = Instant::now() - Duration::from_secs(10);
            let mut last_backend_reported = String::new();
            let ocr_busy = Arc::new(AtomicBool::new(false));

            while !bridge.stop_workers.load(Ordering::Relaxed) {
                while fresh_rx.try_recv().is_ok() {
                    let (mode, disp, edge, qual) = {
                        let c = bridge.capture_cfg.lock().unwrap_or_else(|e| e.into_inner());
                        (c.mode.clone(), c.display, c.max_edge, c.jpeg_quality)
                    };
                    if let Ok(fr) = capture_screen_shared(&mode, disp, edge, qual) {
                        seq = seq.wrapping_add(1).max(1);
                        prev_grid = Some(fr.gray_grid);
                        let cap_meta = bridge.record_captured_frame(seq, fr.mapping, Some(fr.gray_grid));
                        if spawn_async_perception_refresh(
                            &ocr_busy,
                            &bridge,
                            &app,
                            fr.bgra_bytes.clone(),
                            cap_meta,
                        ) {
                            last_ocr_hwnd = cap_meta.fg_hwnd;
                            last_ocr_at = Instant::now();
                        }
                    }
                }

                let busy = bridge.task_busy_atomic.load(Ordering::Relaxed);
                let phase_hearing = {
                    let s = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                    s.phase == "hearing" || s.show_hud
                };
                if !busy && !phase_hearing {
                    thread::sleep(Duration::from_millis(500));
                    continue;
                }

                let cur_hwnd = foreground_window_hwnd();
                if !busy && cur_hwnd == last_ocr_hwnd && last_ocr_at.elapsed() < Duration::from_secs(3) {
                    thread::sleep(Duration::from_millis(450));
                    continue;
                }

                let (mode, disp, edge, qual) = {
                    let c = bridge.capture_cfg.lock().unwrap_or_else(|e| e.into_inner());
                    (c.mode.clone(), c.display, c.max_edge, c.jpeg_quality)
                };
                if let Ok(fr) = capture_screen_shared(&mode, disp, edge, qual) {
                    if fr.backend != last_backend_reported {
                        last_backend_reported = fr.backend.to_string();
                        bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner()).capture_backend =
                            last_backend_reported.clone();
                        emit_snapshot(&app, &bridge);
                    }
                    let (ratio, _) = compute_grid_diff(
                        prev_grid.as_ref(),
                        &fr.gray_grid,
                        fr.mapping.frame_w,
                        fr.mapping.frame_h,
                    );
                    if prev_grid.is_none() || ratio >= 0.025 || cur_hwnd != last_ocr_hwnd {
                        seq = seq.wrapping_add(1).max(1);
                        prev_grid = Some(fr.gray_grid);
                        let cap_meta = bridge.record_captured_frame(seq, fr.mapping, Some(fr.gray_grid));
                        if should_refresh_ocr_on_frame(
                            last_ocr_hwnd,
                            cap_meta.fg_hwnd,
                            ratio,
                            last_ocr_at.elapsed().as_millis() as u64,
                        ) && spawn_async_perception_refresh(
                            &ocr_busy,
                            &bridge,
                            &app,
                            fr.bgra_bytes.clone(),
                            cap_meta,
                        ) {
                            last_ocr_hwnd = cap_meta.fg_hwnd;
                            last_ocr_at = Instant::now();
                        }
                    }
                }
                thread::sleep(if busy {
                    Duration::from_millis(220)
                } else {
                    Duration::from_millis(650)
                });
            }
        })
        .ok();
}
pub fn should_refresh_ocr_on_frame(
    last_ocr_hwnd: isize,
    cur_hwnd: isize,
    change_ratio: f64,
    elapsed_ms: u64,
) -> bool {
    if cur_hwnd != 0 && cur_hwnd != last_ocr_hwnd {
        return true;
    }
    change_ratio >= 0.03 && elapsed_ms >= 1500
}

fn spawn_async_perception_refresh(
    ocr_busy: &Arc<AtomicBool>,
    bridge: &Arc<SessionBridge>,
    app: &AppHandle,
    bgra: Vec<u8>,
    cap_meta: FrameSnapshotMeta,
) -> bool {
    if ocr_busy
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return false;
    }
    let ocr_flag = ocr_busy.clone();
    let ocr_bridge = bridge.clone();
    let ocr_app = app.clone();
    let frame_map = cap_meta.mapping;
    let ocr_seq = cap_meta.seq;
    let ocr_hwnd = cap_meta.fg_hwnd;
    // Dispatch on Tauri's global Tokio blocking pool (safe from plain OS threads like yu-dxgi-stream)
    // so thread-local WinRT OcrEngine stays warm across frames without panicking!
    tauri::async_runtime::spawn_blocking(move || {
        let t_p = Instant::now();
        let (uia_anchors, markers) = std::thread::scope(|s| {
            let h_uia = s.spawn(|| capture_foreground_uia_anchors(frame_map, 28, 120));
            let h_ocr = s.spawn(|| {
                extract_som_markers_from_bgra(&bgra, frame_map.frame_w, frame_map.frame_h, 42)
            });
            (
                h_uia.join().unwrap_or_default(),
                h_ocr.join().unwrap_or_default(),
            )
        });
        let uia_len = uia_anchors.len();
        crate::fast_engine::global_session_preparer()
            .store_snapshot(foreground_window_title(), uia_anchors);
        let ocr_len = markers.len();
        {
            *ocr_bridge.latest_ocr.lock().unwrap_or_else(|e| e.into_inner()) = OcrAnchorCache {
                seq: ocr_seq,
                fg_hwnd: ocr_hwnd,
                frame_w: frame_map.frame_w,
                frame_h: frame_map.frame_h,
                markers,
            };
        }
        let perc_ms = t_p.elapsed().as_secs_f32() * 1000.0;
        {
            let mut snap = ocr_bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.hud_uia_count = uia_len;
            snap.hud_ocr_count = ocr_len;
            snap.hud_perc_ms = (perc_ms * 10.0).round() / 10.0;
        }
        emit_snapshot(&ocr_app, &ocr_bridge);
        ocr_flag.store(false, Ordering::Release);
    });
    true
}

fn emit_snapshot(app: &AppHandle, bridge: &SessionBridge) {
    let snap = bridge.current_snapshot();
    let _ = app.emit_to("island", "island://state", snap);
}

#[allow(dead_code)]
fn map_label_to_phase(label: &str, live_mic: bool) -> (&'static str, String) {
    let low = label.trim().to_ascii_lowercase();
    if low.contains("hear") || low.contains("speak") {
        ("hearing", "HEARING".into())
    } else if low.contains("think") || low.contains("plan") || low.contains("reflect") {
        ("thinking", "THINKING".into())
    } else if low.contains("work") || low.contains("act") || low.contains("run") {
        ("working", "WORKING".into())
    } else if low.contains("pause") || (!live_mic && (low.contains("idle") || low.contains("listen"))) {
        ("paused", "PAUSED".into())
    } else {
        ("idle", if live_mic { "LISTENING".into() } else { "IDLE".into() })
    }
}

#[allow(dead_code)]
pub fn validate_dispatch_gates(
    req_rev: Option<u64>,
    req_gen: Option<u64>,
    req_takeover_epoch: Option<u64>,
    ctrl: &crate::rust_brain::TaskRevisionController,
    cur_takeover_epoch: u64,
    needs_reobserve: bool,
    input_state: InputState,
) -> Result<(), String> {
    if let Some(rv) = req_rev {
        if !ctrl.is_revision_current(rv) {
            return Err(format!("RevisionStale: rejected late action rev={rv}"));
        }
    }
    if let Some(gen) = req_gen {
        if !ctrl.is_generation_current(gen) {
            return Err(format!("GenerationStale: rejected late action gen={gen}"));
        }
    }
    if needs_reobserve {
        return Err(format!(
            "HumanTakeoverReobserveRequired: takeover_epoch={cur_takeover_epoch} requires Reobserve"
        ));
    }
    if let Some(ep) = req_takeover_epoch {
        if ep != cur_takeover_epoch {
            return Err(format!(
                "HumanTakeoverSuperseded: action takeover_epoch={ep} != current={cur_takeover_epoch}"
            ));
        }
    }
    if input_state == InputState::Unknown {
        return Err("UnknownInputState: input state not verified Clean".into());
    }
    Ok(())
}

pub fn assess_command_risk(line: &str, fg_title: &str) -> Option<(&'static str, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let fg_lower = fg_title.to_ascii_lowercase();

    if lower.starts_with("hotkey ") || lower.starts_with("press ") {
        let combo = lower
            .trim_start_matches("hotkey ")
            .trim_start_matches("press ")
            .trim();
        let has = |k: &str| combo.split(['+', ' ', '-']).any(|p| p == k);
        if has("alt") && has("f4") {
            return Some(("关闭当前窗口", format!("即将执行快捷键 {trimmed}")));
        }
        if has("shift") && (has("delete") || has("del")) {
            return Some(("永久删除项目", format!("即将执行快捷键 {trimmed}")));
        }
        if (has("win") || has("super") || has("meta")) && has("l") {
            return Some(("锁定电脑屏幕", format!("即将执行快捷键 {trimmed}")));
        }
        if has("ctrl") && has("w") {
            return Some(("关闭当前标签或文档", format!("即将执行快捷键 {trimmed}")));
        }
        if is_chat_or_pay_window(fg_title, &fg_lower)
            && ((has("ctrl") && (has("enter") || has("return"))) || (has("alt") && has("s")))
        {
            return Some((
                "发送消息或确认提交",
                format!("目标窗口「{fg_title}」即将执行 {trimmed}"),
            ));
        }
    }

    if lower.starts_with("press ") {
        let key = lower.trim_start_matches("press ").trim();
        if (key == "delete" || key == "del") && is_explorer_window(fg_title, &fg_lower) {
            return Some((
                "删除文件或文件夹",
                format!("目标窗口「{fg_title}」即将按下删除键"),
            ));
        }
        if (key == "enter" || key == "return") && is_chat_or_pay_window(fg_title, &fg_lower) {
            return Some((
                "聊天或支付窗口回车提交",
                format!("目标窗口「{fg_title}」即将按下回车发送"),
            ));
        }
    }

    if lower.starts_with("type ") {
        let dangerous_patterns = [
            "rm -rf",
            "del /s",
            "rmdir /s",
            "rd /s",
            "remove-item",
            "format ",
            "shutdown ",
        ];
        if dangerous_patterns.iter().any(|pat| lower.contains(pat)) {
            return Some(("高危系统删除或关机文本", format!("即将输入敏感命令：{trimmed}")));
        }
    }

    None
}

fn is_chat_or_pay_window(title: &str, lower: &str) -> bool {
    let zh_keys = ["微信", "钉钉", "飞书", "企业微信", "支付宝", "付款", "支付", "收银台"];
    let en_keys = ["wechat", "qq", "telegram", "discord", "slack", "dingtalk", "feishu", "alipay", "checkout"];
    zh_keys.iter().any(|k| title.contains(k)) || en_keys.iter().any(|k| lower.contains(k))
}

fn is_explorer_window(title: &str, lower: &str) -> bool {
    title.contains("文件资源管理器") || lower.contains("explorer")
}

#[allow(dead_code)]
pub fn check_stale_click(
    frame_seq: Option<u32>,
    meta: Option<FrameSnapshotMeta>,
    latest_seq: u32,
    cur_hwnd: isize,
    max_age_ms: u64,
    max_seq_lag: u32,
) -> Result<(), String> {
    if let Some(m) = meta {
        if m.fg_hwnd != 0 && cur_hwnd != 0 && m.fg_hwnd != cur_hwnd {
            return Err(format!(
                "stale_frame: foreground_window_changed (frame_hwnd={}, cur_hwnd={})",
                m.fg_hwnd, cur_hwnd
            ));
        }
        if let Some(req_seq) = frame_seq {
            if latest_seq > req_seq && (latest_seq - req_seq) > max_seq_lag {
                return Err(format!(
                    "stale_frame: seq_lag={} (req_seq={}, latest_seq={})",
                    latest_seq - req_seq,
                    req_seq,
                    latest_seq
                ));
            }
        }
        let age_ms = m.captured_at.elapsed().as_millis() as u64;
        let has_newer_frame = frame_seq.is_some_and(|req_seq| latest_seq > req_seq);
        if has_newer_frame && age_ms > max_age_ms {
            return Err(format!(
                "stale_frame: age_ms={} exceeds {}ms with newer frame (latest_seq={})",
                age_ms, max_age_ms, latest_seq
            ));
        }
    } else if let Some(req_seq) = frame_seq {
        if latest_seq > req_seq && (latest_seq - req_seq) > max_seq_lag {
            return Err(format!(
                "stale_frame: evicted_seq_lag={} (req_seq={}, latest_seq={})",
                latest_seq - req_seq,
                req_seq,
                latest_seq
            ));
        }
    }
    Ok(())
}

/// Pre-click ±60×±40 local visual verification: if a newer frame arrived after the model's
/// reference frame and the local area around `target_xy` changed by >= 15%, block the stale click
/// (e.g. a WeChat context menu vanished or a list scrolled inside the same HWND).
#[allow(dead_code)]
pub fn check_local_region_stale(
    req_meta: Option<&FrameSnapshotMeta>,
    latest_meta: Option<&FrameSnapshotMeta>,
    target_xy: Option<(f64, f64)>,
) -> Result<(), String> {
    let (Some(req), Some(latest), Some((tx, ty))) = (req_meta, latest_meta, target_xy) else {
        return Ok(());
    };
    if latest.seq <= req.seq {
        return Ok(());
    }
    let (Some(req_grid), Some(latest_grid)) = (&req.gray_grid, &latest.gray_grid) else {
        return Ok(());
    };
    let ratio = compute_local_region_diff(
        req_grid,
        latest_grid,
        (req.mapping.frame_w, req.mapping.frame_h),
        (tx, ty),
        (LOCAL_REGION_HALF_W_PX, LOCAL_REGION_HALF_H_PX),
    );
    if ratio >= LOCAL_REGION_CHANGED_THRESHOLD {
        return Err(format!(
            "stale_frame: target_region_changed ({:.0}% around {},{})",
            ratio * 100.0,
            tx.round() as i32,
            ty.round() as i32
        ));
    }
    Ok(())
}

#[allow(dead_code)]
pub fn rewrite_pointer_with_ocr(
    line: &str,
    target_xy: Option<(f64, f64)>,
    ocr: &OcrAnchorCache,
    cur_hwnd: isize,
    mapping: FrameMapping,
    snap_radius_px: f64,
) -> Result<OcrRewriteOutcome, String> {
    let trimmed = line.trim();
    let (verb_raw, rest_raw) = match trimmed.split_once(char::is_whitespace) {
        Some((v, r)) => (v.to_ascii_lowercase(), r.trim()),
        None => (trimmed.to_ascii_lowercase(), ""),
    };

    let ocr_hwnd_ok = ocr.fg_hwnd == 0 || cur_hwnd == 0 || ocr.fg_hwnd == cur_hwnd;
    let scale_x = if ocr.frame_w > 0 && mapping.frame_w > 0 {
        mapping.frame_w as f64 / ocr.frame_w as f64
    } else {
        1.0
    };
    let scale_y = if ocr.frame_h > 0 && mapping.frame_h > 0 {
        mapping.frame_h as f64 / ocr.frame_h as f64
    } else {
        1.0
    };

    if verb_raw == "click_text" {
        let query = rest_raw.trim_matches('"').trim_matches('\'').trim();
        if query.is_empty() {
            return Err("ocr_text_empty".into());
        }
        if !ocr_hwnd_ok || ocr.markers.is_empty() {
            return Err(format!("ocr_text_not_found: {query} (no fresh ocr markers)"));
        }
        let hint_in_ocr = target_xy.map(|(x, y)| (x / scale_x, y / scale_y));
        if let Some(m) = find_marker_by_text(&ocr.markers, query, hint_in_ocr) {
            let sx = (m.cx as f64 * scale_x).round();
            let sy = (m.cy as f64 * scale_y).round();
            let rewritten = format!("click {} {}", sx as i32, sy as i32);
            return Ok(OcrRewriteOutcome {
                line: rewritten,
                target_xy: Some((sx, sy)),
                note: Some(format!(
                    "click_text:{query}->{}@({},{})[seq={}]",
                    m.text, sx as i32, sy as i32, ocr.seq
                )),
            });
        }
        return Err(format!("ocr_text_not_found: {query}"));
    }

    if matches!(
        verb_raw.as_str(),
        "click" | "double" | "double_click" | "right_click"
    ) && ocr_hwnd_ok
        && !ocr.markers.is_empty()
    {
        let parts: Vec<&str> = rest_raw.split_whitespace().collect();
        if parts.len() >= 2 {
            if let (Ok(fx), Ok(fy)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                let fx_ocr = fx / scale_x;
                let fy_ocr = fy / scale_y;
                if let Some(m) = snap_point_to_marker(&ocr.markers, fx_ocr, fy_ocr, snap_radius_px) {
                    let sx = (m.cx as f64 * scale_x).round();
                    let sy = (m.cy as f64 * scale_y).round();
                    let shift = ((sx - fx).powi(2) + (sy - fy).powi(2)).sqrt();
                    if shift >= 2.0 {
                        let tail = if parts.len() > 2 {
                            format!(" {}", parts[2..].join(" "))
                        } else {
                            String::new()
                        };
                        let rewritten = format!("{verb_raw} {} {}{tail}", sx as i32, sy as i32);
                        return Ok(OcrRewriteOutcome {
                            line: rewritten,
                            target_xy: Some((sx, sy)),
                            note: Some(format!(
                                "ocr_snap:{}@({},{}) shift={:.1}px",
                                m.text, sx as i32, sy as i32, shift
                            )),
                        });
                    }
                }
            }
        }
    }

    Ok(OcrRewriteOutcome {
        line: line.to_string(),
        target_xy,
        note: None,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        assess_command_risk, check_local_region_stale, check_stale_click, map_label_to_phase,
        rewrite_pointer_with_ocr, should_refresh_ocr_on_frame, FrameSnapshotMeta, OcrAnchorCache,
        GRID_H, GRID_W,
    };
    use crate::win_input::FrameMapping;
    use crate::winrt_ocr::OcrMarker;
    use std::time::{Duration, Instant};

    #[test]
    fn phase_mapping_tracks_mic_and_activity_labels() {
        assert_eq!(
            map_label_to_phase("Listening", true),
            ("idle", "LISTENING".to_string())
        );
        assert_eq!(
            map_label_to_phase("Listening", false),
            ("paused", "PAUSED".to_string())
        );
        assert_eq!(
            map_label_to_phase("Hearing", true),
            ("hearing", "HEARING".to_string())
        );
        assert_eq!(
            map_label_to_phase("Thinking", true),
            ("thinking", "THINKING".to_string())
        );
        assert_eq!(
            map_label_to_phase("Action", true),
            ("working", "WORKING".to_string())
        );
    }

    #[test]
    fn risk_gate_catches_dangerous_actions_and_allows_normal_clicks() {
        assert!(assess_command_risk("hotkey alt+f4", "记事本").is_some());
        assert!(assess_command_risk("press return", "微信").is_some());
        assert!(assess_command_risk("type rm -rf /tmp/test", "Windows PowerShell").is_some());
        assert!(assess_command_risk("click 500 320", "微信").is_none());
        assert!(assess_command_risk("press return", "记事本").is_none());
    }

    #[test]
    fn stale_click_guard_rejects_window_switch_and_old_frames() {
        let map = FrameMapping {
            frame_w: 1280,
            frame_h: 720,
            bounds_x: 0,
            bounds_y: 0,
            bounds_w: 1920,
            bounds_h: 1080,
        };
        let fresh = FrameSnapshotMeta {
            seq: 10,
            mapping: map,
            fg_hwnd: 1001,
            captured_at: Instant::now(),
            gray_grid: None,
        };
        assert!(check_stale_click(Some(10), Some(fresh), 11, 1001, 4500, 4).is_ok());
        assert!(check_stale_click(Some(10), Some(fresh), 11, 2002, 4500, 4)
            .unwrap_err()
            .contains("foreground_window_changed"));
        assert!(check_stale_click(Some(10), Some(fresh), 16, 1001, 4500, 4)
            .unwrap_err()
            .contains("seq_lag"));
        let old = FrameSnapshotMeta {
            seq: 10,
            mapping: map,
            fg_hwnd: 1001,
            captured_at: Instant::now() - Duration::from_secs(6),
            gray_grid: None,
        };
        // Static screen (no newer frame) stays allowed; newer frame + old age is blocked
        assert!(check_stale_click(Some(10), Some(old), 10, 1001, 4500, 4).is_ok());
        assert!(check_stale_click(Some(10), Some(old), 11, 1001, 4500, 4)
            .unwrap_err()
            .contains("age_ms"));
    }

    #[test]
    fn ocr_rewrite_supports_click_text_and_coordinate_snap() {
        let map = FrameMapping {
            frame_w: 1280,
            frame_h: 720,
            bounds_x: 0,
            bounds_y: 0,
            bounds_w: 1920,
            bounds_h: 1080,
        };
        let cache = OcrAnchorCache {
            seq: 5,
            fg_hwnd: 1001,
            frame_w: 1280,
            frame_h: 720,
            markers: vec![OcrMarker {
                id: 1,
                text: "撤回".into(),
                cx: 512,
                cy: 268,
                w: 44,
                h: 22,
            }],
        };
        let out1 =
            rewrite_pointer_with_ocr("click_text \"撤回\"", None, &cache, 1001, map, 22.0)
                .expect("click_text should resolve");
        assert_eq!(out1.line, "click 512 268");
        assert_eq!(out1.target_xy, Some((512.0, 268.0)));

        // Near-miss just outside the "撤回" box (cx=512, cy=268, w=44, h=22 -> top edge 257)
        let out2 =
            rewrite_pointer_with_ocr("click 502 254", Some((502.0, 254.0)), &cache, 1001, map, 22.0)
                .expect("snap should succeed");
        assert_eq!(out2.line, "click 512 268");
        assert_eq!(out2.target_xy, Some((512.0, 268.0)));
        assert!(out2.note.unwrap().contains("ocr_snap:撤回"));

        // Far away click must remain untouched
        let out3 =
            rewrite_pointer_with_ocr("click 100 100", Some((100.0, 100.0)), &cache, 1001, map, 22.0)
                .expect("far click should stay");
        assert_eq!(out3.line, "click 100 100");
        assert!(out3.note.is_none());
    }

    #[test]
    fn local_region_stale_guard_catches_target_change_and_allows_distant_change() {
        let map = FrameMapping {
            frame_w: 1280,
            frame_h: 720,
            bounds_x: 0,
            bounds_y: 0,
            bounds_w: 1920,
            bounds_h: 1080,
        };
        let g1 = [80i16; GRID_W * GRID_H];
        let mut g2 = g1;
        for gy in 15..=21 {
            for gx in 28..=36 {
                g2[gy * GRID_W + gx] = 220;
            }
        }
        let m1 = FrameSnapshotMeta {
            seq: 10,
            mapping: map,
            fg_hwnd: 1001,
            captured_at: Instant::now(),
            gray_grid: Some(g1),
        };
        let m2 = FrameSnapshotMeta {
            seq: 11,
            mapping: map,
            fg_hwnd: 1001,
            captured_at: Instant::now(),
            gray_grid: Some(g2),
        };
        // Clicking inside changed target area (640, 360) must be rejected
        let err = check_local_region_stale(Some(&m1), Some(&m2), Some((640.0, 360.0)))
            .unwrap_err();
        assert!(err.contains("target_region_changed"), "unexpected err: {err}");
        // Clicking far away (120, 100) stays allowed
        assert!(check_local_region_stale(Some(&m1), Some(&m2), Some((120.0, 100.0))).is_ok());
    }

    #[test]
    fn ocr_refresh_triggers_on_window_switch_or_significant_change() {
        assert!(should_refresh_ocr_on_frame(1001, 2002, 0.0, 100));
        assert!(!should_refresh_ocr_on_frame(1001, 1001, 0.05, 500));
        assert!(should_refresh_ocr_on_frame(1001, 1001, 0.05, 1600));
        assert!(!should_refresh_ocr_on_frame(1001, 1001, 0.01, 3000));
    }

    #[test]
    fn dispatch_gates_enforce_generation_takeover_reobserve_and_input_state() {
        use super::validate_dispatch_gates;
        use crate::win_input::InputState;

        let ctrl = crate::rust_brain::TaskRevisionController::new();
        let (_tid, rev, gen1) = ctrl.begin_new_task_with_generation();

        assert!(validate_dispatch_gates(
            Some(rev),
            Some(gen1),
            Some(2),
            &ctrl,
            2,
            false,
            InputState::Clean,
        )
        .is_ok());

        // Stale intent_generation rejected
        let gen2 = ctrl.advance_intent_generation();
        assert!(gen2 > gen1);
        let err_gen = validate_dispatch_gates(
            Some(rev),
            Some(gen1),
            Some(2),
            &ctrl,
            2,
            false,
            InputState::Clean,
        )
        .unwrap_err();
        assert!(err_gen.contains("GenerationStale"), "unexpected: {err_gen}");

        // Pending Reobserve after human takeover rejected
        let err_reobs = validate_dispatch_gates(
            Some(rev),
            Some(gen2),
            Some(2),
            &ctrl,
            2,
            true,
            InputState::Clean,
        )
        .unwrap_err();
        assert!(
            err_reobs.contains("HumanTakeoverReobserveRequired"),
            "unexpected: {err_reobs}"
        );

        // Superseded takeover_epoch rejected
        let err_ep = validate_dispatch_gates(
            Some(rev),
            Some(gen2),
            Some(2),
            &ctrl,
            3,
            false,
            InputState::Clean,
        )
        .unwrap_err();
        assert!(
            err_ep.contains("HumanTakeoverSuperseded"),
            "unexpected: {err_ep}"
        );

        // Unknown input state still rejected
        let err_unk = validate_dispatch_gates(
            Some(rev),
            Some(gen2),
            Some(3),
            &ctrl,
            3,
            false,
            InputState::Unknown,
        )
        .unwrap_err();
        assert!(err_unk.contains("UnknownInputState"), "unexpected: {err_unk}");
    }
}
