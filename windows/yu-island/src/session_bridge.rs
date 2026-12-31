use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tauri::{AppHandle, Emitter};
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::{connect_async, tungstenite::Message};

use crate::audio_io::{
    spawn_speaker_peak_monitor, spawn_wasapi_loopback_worker, spawn_wasapi_mic_worker,
    AdaptiveSpeechGate, MicChunk, TtsSpeaker,
};
use crate::brain_supervisor::BrainSupervisor;
use crate::dpapi_store::{load_local_settings, save_local_settings};
use crate::dxgi_capture::{
    capture_screen_with_fallback, compute_grid_diff, compute_local_region_diff, pack_media_packet,
    DxgiScreenCapturer, GRID_H, GRID_W,
};
use crate::llm_client::DirectLlmConfig;
use crate::ort_engine::{
    resample_pcm24k_bytes_to_16k_i16, RustSenseVoiceAsr, RustSileroVad,
};
use crate::rust_brain::{
    is_noise_transcript, is_revoke_utterance, run_standalone_rust_goal_with_prior,
    run_standalone_rust_partial_goal, should_delegate_to_python_sidecar, stable_common_prefix,
};
use crate::win32_island::{foreground_window_hwnd, foreground_window_title};
use crate::win_input::{
    current_input_state, execute_wire_command, release_all_inputs_and_verify,
    safe_initialize_input_state, FrameMapping, InputState,
};
use crate::win_uia::{capture_foreground_uia_anchors, format_uia_context};
use crate::winrt_ocr::{
    extract_som_markers_from_bgra, extract_som_markers_from_jpeg, find_marker_by_text,
    format_som_context, snap_point_to_marker, OcrMarker,
};

pub const STALE_CLICK_MAX_AGE_MS: u64 = 4500;
pub const STALE_CLICK_MAX_SEQ_LAG: u32 = 4;
pub const OCR_SNAP_MAX_DIST_PX: f64 = 22.0;
pub const LOCAL_REGION_HALF_W_PX: f64 = 60.0;
pub const LOCAL_REGION_HALF_H_PX: f64 = 40.0;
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

#[derive(Debug, Clone, Copy)]
pub struct FrameSnapshotMeta {
    pub seq: u32,
    pub mapping: FrameMapping,
    pub fg_hwnd: isize,
    pub captured_at: Instant,
    pub gray_grid: Option<[i16; GRID_W * GRID_H]>,
}

#[derive(Debug, Clone, Default)]
pub struct OcrAnchorCache {
    pub seq: u32,
    pub fg_hwnd: isize,
    pub frame_w: u32,
    pub frame_h: u32,
    pub markers: Vec<OcrMarker>,
}

#[derive(Debug, Clone)]
pub struct OcrRewriteOutcome {
    pub line: String,
    pub target_xy: Option<(f64, f64)>,
    pub note: Option<String>,
}

pub enum WsOutPacket {
    Text(String),
    Binary(Vec<u8>),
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
    pub http: reqwest::Client,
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
    ws_tx: Mutex<Option<mpsc::UnboundedSender<WsOutPacket>>>,
    fresh_req_tx: Mutex<Option<std::sync::mpsc::Sender<String>>>,
    pending_confirms: Mutex<HashMap<String, oneshot::Sender<bool>>>,
    confirm_seq: AtomicU64,
    session_t0: Mutex<Instant>,
    pub desktop_input_lock: Arc<tokio::sync::Mutex<()>>,
}

impl SessionBridge {
    pub fn new(
        supervisor: Arc<BrainSupervisor>,
        is_admin: bool,
        screen_w: i32,
        screen_h: i32,
    ) -> Self {
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()
            .expect("failed to build loopback HTTP client");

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
            connected: false,
            session_id: String::new(),
            phase: "connecting".into(),
            status_label: "BOOTING".into(),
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
            http,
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
            ws_tx: Mutex::new(None),
            fresh_req_tx: Mutex::new(None),
            pending_confirms: Mutex::new(HashMap::new()),
            confirm_seq: AtomicU64::new(1),
            session_t0: Mutex::new(Instant::now()),
            desktop_input_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    pub fn current_snapshot(&self) -> IslandSnapshot {
        self.snapshot.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn elapsed_session_secs(&self) -> f64 {
        self.session_t0.lock().unwrap_or_else(|e| e.into_inner()).elapsed().as_secs_f64()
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

    pub fn lookup_frame_meta(&self, frame_seq: Option<u32>) -> Option<FrameSnapshotMeta> {
        let hist = self.frame_history.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(target_seq) = frame_seq {
            if let Some(found) = hist.iter().rev().find(|m| m.seq == target_seq) {
                return Some(*found);
            }
        }
        hist.back().copied()
    }

    pub fn latest_frame_meta(&self) -> Option<FrameSnapshotMeta> {
        self.frame_history.lock().unwrap_or_else(|e| e.into_inner()).back().copied()
    }

    pub fn send_ws_json(&self, payload: Value) -> Result<(), String> {
        let guard = self.ws_tx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = guard.as_ref() {
            tx.send(WsOutPacket::Text(payload.to_string()))
                .map_err(|_| "Brain session WebSocket closed".to_string())
        } else {
            Err("Brain session not connected yet".to_string())
        }
    }

    pub fn send_ws_binary(&self, bytes: Vec<u8>) -> Result<(), String> {
        let guard = self.ws_tx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = guard.as_ref() {
            tx.send(WsOutPacket::Binary(bytes))
                .map_err(|_| "Brain session WebSocket closed".to_string())
        } else {
            Err("Brain session not connected yet".to_string())
        }
    }

    pub fn submit_text(&self, text: &str) -> Result<(), String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        self.tts.stop();
        self.task_busy_atomic.store(true, Ordering::Relaxed);
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.phase = "working".into();
            snap.status_label = "WORKING".into();
            snap.active_task = trimmed.to_string();
        }
        self.send_ws_json(json!({
            "type": "input.text.append",
            "data": { "text": trimmed }
        }))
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
        let etype = if enabled { "live.start" } else { "live.stop" };
        self.send_ws_json(json!({ "type": etype, "data": {} }))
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
        let _ = self.send_ws_json(json!({
            "type": "client.state",
            "data": {
                "interaction_mode": normalized,
                "drive_consent": normalized == "drive"
            }
        }));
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
        self.reject_all_pending_confirms();
        self.tts.stop();
        self.task_busy_atomic.store(false, Ordering::Relaxed);
        {
            let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.active_task.clear();
            snap.phase = if snap.live_mic { "idle".into() } else { "paused".into() };
            snap.status_label = if snap.live_mic { "LISTENING".into() } else { "PAUSED".into() };
        }
        self.send_ws_json(json!({
            "type": "computer.input.nack",
            "data": { "scope": "user_stop" }
        }))
    }

    pub async fn sync_saved_settings_to_brain(&self) {
        let saved = load_local_settings(&self.supervisor.data_dir);
        if saved.is_empty() {
            return;
        }
        let mut llm = Map::new();
        if let Some(v) = saved.get("url").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            llm.insert("base_url".into(), Value::String(v.to_string()));
        }
        if let Some(v) = saved.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            llm.insert("model".into(), Value::String(v.to_string()));
        }
        if let Some(v) = saved.get("token").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            llm.insert("api_key".into(), Value::String(v.to_string()));
        }

        let mut asr = Map::new();
        if let Some(v) = saved.get("asr_mode").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            asr.insert("mode".into(), Value::String(v.to_string()));
        }
        if let Some(v) = saved.get("asr_language").and_then(Value::as_str) {
            asr.insert("language".into(), Value::String(v.to_string()));
        }
        if let Some(v) = saved.get("asr_api_key").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            asr.insert("api_key".into(), Value::String(v.to_string()));
        }

        let mut cap = Map::new();
        if let Some(v) = saved.get("capture_mode").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            cap.insert("mode".into(), Value::String(v.to_string()));
        }

        if llm.is_empty() && asr.is_empty() && cap.is_empty() {
            return;
        }
        let body = json!({ "llm": llm, "asr": asr, "capture": cap });
        let _ = self
            .http
            .post(self.supervisor.config_url())
            .json(&body)
            .send()
            .await;
    }
}

pub fn spawn_session_worker(app: AppHandle, bridge: Arc<SessionBridge>, dry_run: bool) {
    // 1. Start WASAPI 24kHz live microphone + CoreAudio speaker echo gate worker
    let spk_peak = spawn_speaker_peak_monitor(bridge.stop_workers.clone());
    let loopback_active = Arc::new(AtomicBool::new(false));
    let echo_offload = Arc::new(AtomicBool::new(false));
    let (loop_tx, mut loop_rx) = mpsc::unbounded_channel::<MicChunk>();
    spawn_wasapi_loopback_worker(
        bridge.live_mic_atomic.clone(),
        loopback_active.clone(),
        bridge.stop_workers.clone(),
        loop_tx,
    );
    let (mic_tx, mut mic_rx) = mpsc::unbounded_channel::<MicChunk>();
    let app_lvl = app.clone();
    let lvl_cb = Arc::new(move |lvl: f32| {
        let _ = app_lvl.emit_to("island", "island://mic-level", json!({ "level": lvl }));
    });
    spawn_wasapi_mic_worker(
        bridge.live_mic_atomic.clone(),
        bridge.tts.busy.clone(),
        spk_peak,
        echo_offload.clone(),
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
                            let engine_mode = settings
                                .get("execution_engine")
                                .and_then(Value::as_str)
                                .unwrap_or("rust_first");
                            if engine_mode == "hybrid_legacy"
                                || should_delegate_to_python_sidecar(&stable)
                            {
                                continue;
                            }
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
                            let engine_mode = settings
                                .get("execution_engine")
                                .and_then(Value::as_str)
                                .unwrap_or("rust_first");
                            let use_rust_first = engine_mode != "hybrid_legacy"
                                && !should_delegate_to_python_sidecar(&clean);
                            if use_rust_first {
                                if let Some(llm_cfg) = DirectLlmConfig::from_settings(&settings) {
                                    let app_run = app_asr.clone();
                                    let br_run = bridge_asr.clone();
                                    let clean_log = clean.clone();
                                    append_rust_voice_log(
                                        &bridge_asr.supervisor.data_dir,
                                        &format!("DISPATCH_RUST url={} model={} text={clean_log:?}", llm_cfg.base_url, llm_cfg.model),
                                    );
                                    tauri::async_runtime::spawn(async move {
                                        let t0 = Instant::now();
                                        let res = run_standalone_rust_goal_with_prior(
                                            app_run.clone(),
                                            br_run.clone(),
                                            llm_cfg,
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
                                                if br_run.submit_text(&clean).is_err() {
                                                    let _ = app_run.emit_to(
                                                        "island",
                                                        "island://bubble",
                                                        json!({ "text": format!("Rust 引擎报错：{err}"), "kind": "error" }),
                                                    );
                                                }
                                            }
                                        }
                                    });
                                    continue;
                                }
                            }
                            append_rust_voice_log(
                                &bridge_asr.supervisor.data_dir,
                                &format!("DISPATCH_PYTHON text={clean:?}"),
                            );
                            if bridge_asr.submit_text(&clean).is_err() {
                                if let Some(llm_cfg) = DirectLlmConfig::from_settings(&settings) {
                                    let app_run = app_asr.clone();
                                    let br_run = bridge_asr.clone();
                                    tauri::async_runtime::spawn(async move {
                                        if let Err(err) = run_standalone_rust_goal_with_prior(
                                            app_run.clone(),
                                            br_run.clone(),
                                            llm_cfg,
                                            clean,
                                            prior,
                                        )
                                        .await
                                        {
                                            append_rust_voice_log(
                                                &br_run.supervisor.data_dir,
                                                &format!("RUST_FALLBACK_ERR err={err}"),
                                            );
                                            let _ = app_run.emit_to(
                                                "island",
                                                "island://bubble",
                                                json!({ "text": format!("Rust 引擎报错：{err}"), "kind": "error" }),
                                            );
                                        }
                                    });
                                }
                            }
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

    let bridge_loop = bridge.clone();
    let loop_offload_flag = loopback_active.clone();
    let echo_offload_loop = echo_offload.clone();
    tauri::async_runtime::spawn(async move {
        let loop_seq = AtomicU32::new(0);
        while let Some(chunk) = loop_rx.recv().await {
            let live = bridge_loop.live_mic_atomic.load(Ordering::Relaxed);
            let conn = bridge_loop.current_snapshot().connected;
            echo_offload_loop.store(
                live && conn && loop_offload_flag.load(Ordering::Relaxed),
                Ordering::Relaxed,
            );
            if !live || !conn {
                continue;
            }
            let seq = loop_seq.fetch_add(1, Ordering::Relaxed) + 1;
            let pkt = pack_media_packet(3, bridge_loop.elapsed_session_secs(), seq, &chunk.pcm24k);
            let _ = bridge_loop.send_ws_binary(pkt);
        }
    });

    let bridge_mic = bridge.clone();
    tauri::async_runtime::spawn(async move {
        let aud_seq = AtomicU32::new(0);
        let mut last_cfg_check = Instant::now() - Duration::from_secs(10);
        let mut rust_first_voice = false;
        while let Some(chunk) = mic_rx.recv().await {
            if !bridge_mic.live_mic_atomic.load(Ordering::Relaxed) {
                echo_offload.store(false, Ordering::Relaxed);
                continue;
            }
            if last_cfg_check.elapsed() >= Duration::from_secs(2) {
                last_cfg_check = Instant::now();
                let settings = load_local_settings(&bridge_mic.supervisor.data_dir);
                let engine_mode = settings
                    .get("execution_engine")
                    .and_then(Value::as_str)
                    .unwrap_or("rust_first");
                rust_first_voice = engine_mode != "hybrid_legacy"
                    && DirectLlmConfig::from_settings(&settings).is_some()
                    && crate::ort_engine::resolve_sensevoice_model_paths().is_some();
            }
            let conn = bridge_mic.current_snapshot().connected;
            echo_offload.store(
                conn && !rust_first_voice && loopback_active.load(Ordering::Relaxed),
                Ordering::Relaxed,
            );
            if conn && !rust_first_voice {
                let seq = aud_seq.fetch_add(1, Ordering::Relaxed) + 1;
                let pkt = pack_media_packet(2, bridge_mic.elapsed_session_secs(), seq, &chunk.pcm24k);
                let _ = bridge_mic.send_ws_binary(pkt);
            } else {
                let _ = offline_aud_tx.try_send(chunk.pcm24k);
            }
        }
    });

    // 2. Start dedicated DXGI Desktop Duplication (GDI fallback) screen stream worker
    let (fresh_tx, fresh_rx) = std::sync::mpsc::channel::<String>();
    *bridge.fresh_req_tx.lock().unwrap_or_else(|e| e.into_inner()) = Some(fresh_tx);
    spawn_dxgi_stream_thread(app.clone(), bridge.clone(), fresh_rx);

    // 2b. Idle Pure-Rust JEPA Auto-Evolve Daemon (trains SafeTensors v3 on every +100 new real trajectories)
    {
        let app_ev = app.clone();
        let br_ev = bridge.clone();
        thread::Builder::new()
            .name("yu-jepa-evolve".into())
            .spawn(move || {
                // YU-PERF-3.1 Gate 1 freeze: formal JEPA training & model promotion remain frozen
                // until Gate 4 acceptance passes (existing data & weights are preserved untouched).
                if std::env::var("YU_JEPA_EVOLVE_ENABLED").as_deref() != Ok("1") {
                    return;
                }
                let traj_dir = yu_jepa_train::npz::default_trajectories_dir();
                let events_path = traj_dir.join("events.jsonl");
                let count_lines = || -> usize {
                    std::fs::read_to_string(&events_path)
                        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
                        .unwrap_or(0)
                };
                let mut last_trained_count = count_lines();
                let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
                let out_path = std::path::PathBuf::from(home)
                    .join(".yu-control")
                    .join("models")
                    .join("latent_predictor_v3.safetensors");

                while !br_ev.stop_workers.load(Ordering::Relaxed) {
                    for _ in 0..900 {
                        if br_ev.stop_workers.load(Ordering::Relaxed) {
                            return;
                        }
                        thread::sleep(Duration::from_secs(1));
                    }
                    if br_ev.task_busy_atomic.load(Ordering::Relaxed) {
                        continue;
                    }
                    let cur_count = count_lines();
                    if cur_count >= last_trained_count + 100 {
                        let (real, _) = yu_jepa_train::npz::load_real_trajectories(
                            &traj_dir, 384, 1920.0, 1080.0, true,
                        );
                        if real.len() >= 64 {
                            let tcfg = yu_jepa_train::trainer::TrainConfig {
                                epochs: 35,
                                batch_size: 32,
                                lr: 2.0e-3,
                                lambda_sigreg: 0.05,
                                seed: 20261229,
                                ..Default::default()
                            };
                            if let Ok(rep) = yu_jepa_train::trainer::train_and_promote_chronological(
                                &real, &out_path, &tcfg, false,
                            ) {
                                last_trained_count = cur_count;
                                if rep.promoted {
                                    let mut snap = br_ev
                                        .snapshot
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    snap.hud_jepa_label = "JEPA v3 · PROMOTED".into();
                                    drop(snap);
                                    emit_snapshot(&app_ev, &br_ev);
                                }
                            }
                        }
                    }
                }
            })
            .ok();
    }

    // 3. Main Brain supervisor & /v1/session WebSocket loop
    tauri::async_runtime::spawn(async move {
        if let Err(err) = bridge
            .supervisor
            .ensure_brain_running(&bridge.http, dry_run)
            .await
        {
            {
                let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                snap.connected = false;
                snap.phase = "offline".into();
                snap.status_label = "OFFLINE".into();
                snap.bubble_text = err;
            }
            emit_snapshot(&app, &bridge);
        } else {
            bridge.sync_saved_settings_to_brain().await;
        }

        let ws_url = bridge.supervisor.ws_url();
        let mut task_ring: VecDeque<TaskEntry> = VecDeque::with_capacity(32);

        loop {
            match connect_async(&ws_url).await {
                Ok((ws_stream, _)) => {
                    // Never assume Clean on startup/reconnect: run explicit OS high-bit verification.
                    let _ = safe_initialize_input_state();
                    *bridge.session_t0.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
                    let (mut write, mut read) = ws_stream.split();
                    let (tx, mut rx) = mpsc::unbounded_channel::<WsOutPacket>();
                    {
                        *bridge.ws_tx.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx.clone());
                    }

                    let live_pref = bridge.live_mic_atomic.load(Ordering::Relaxed);
                    let cur_mode = bridge.current_snapshot().interaction_mode;
                    let eff_mode = if dry_run { "guide".to_string() } else { cur_mode };
                    let hello = json!({
                        "type": "session.create",
                        "data": {
                            "mode": if eff_mode == "drive" { "drive" } else { "dry-run" },
                            "interaction_mode": eff_mode,
                            "modes": ["drive", "dry-run"],
                            "live": live_pref,
                            "capabilities": ["virtual_cursor"]
                        }
                    });
                    let _ = tx.send(WsOutPacket::Text(hello.to_string()));

                    let writer = tokio::spawn(async move {
                        while let Some(pkt) = rx.recv().await {
                            let ws_msg = match pkt {
                                WsOutPacket::Text(s) => Message::Text(s.into()),
                                WsOutPacket::Binary(b) => Message::Binary(b.into()),
                            };
                            if write.send(ws_msg).await.is_err() {
                                break;
                            }
                        }
                    });

                    while let Some(frame_res) = read.next().await {
                        let Ok(msg) = frame_res else { break };
                        let Message::Text(raw_txt) = msg else { continue };
                        let Ok(parsed) = serde_json::from_str::<Value>(&raw_txt) else {
                            continue;
                        };
                        let etype = parsed.get("type").and_then(Value::as_str).unwrap_or("");
                        let data = parsed.get("data").cloned().unwrap_or_else(|| json!({}));

                        handle_brain_event(&app, &bridge, &mut task_ring, etype, &data, &tx).await;
                    }

                    {
                        let _ = crate::rust_brain::global_revision_controller().cancel_active_task();
                        let _ = release_all_inputs_and_verify();
                        *bridge.ws_tx.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        bridge.task_busy_atomic.store(false, Ordering::Relaxed);
                        let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                        snap.connected = false;
                        snap.phase = "offline".into();
                        snap.status_label = "RECONNECTING".into();
                        snap.active_task.clear();
                    }
                    writer.abort();
                    emit_snapshot(&app, &bridge);
                }
                Err(_) => {
                    let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                    snap.connected = false;
                    snap.phase = "offline".into();
                    snap.status_label = "OFFLINE".into();
                    drop(snap);
                    emit_snapshot(&app, &bridge);
                }
            }
            tokio::time::sleep(Duration::from_millis(1400)).await;
        }
    });
}

fn spawn_dxgi_stream_thread(
    app: AppHandle,
    bridge: Arc<SessionBridge>,
    fresh_rx: std::sync::mpsc::Receiver<String>,
) {
    thread::Builder::new()
        .name("yu-dxgi-stream".into())
        .spawn(move || {
            let mut dxgi_slot: Option<DxgiScreenCapturer> = None;
            let mut prev_grid: Option<[i16; GRID_W * GRID_H]> = None;
            let mut seq: u32 = 0;
            let mut last_sent_at = Instant::now() - Duration::from_secs(10);
            let mut last_ocr_hwnd: isize = 0;
            let mut last_ocr_at = Instant::now() - Duration::from_secs(10);
            let mut last_backend_reported = String::new();
            let ocr_busy = Arc::new(AtomicBool::new(false));

            while !bridge.stop_workers.load(Ordering::Relaxed) {
                let connected = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner()).connected;
                if !connected {
                    prev_grid = None;
                    thread::sleep(Duration::from_millis(250));
                    continue;
                }

                // Handle urgent post-action fresh_frame requests immediately
                while let Ok(req_id) = fresh_rx.try_recv() {
                    let (mode, disp, edge, qual) = {
                        let c = bridge.capture_cfg.lock().unwrap_or_else(|e| e.into_inner());
                        (c.mode.clone(), c.display, c.max_edge, c.jpeg_quality)
                    };
                    match capture_screen_with_fallback(&mut dxgi_slot, &mode, disp, edge, qual) {
                        Ok(fr) => {
                            seq = seq.wrapping_add(1).max(1);
                            prev_grid = Some(fr.gray_grid);
                            last_sent_at = Instant::now();
                            let cap_meta = bridge.record_captured_frame(seq, fr.mapping, Some(fr.gray_grid));
                            let bin = pack_media_packet(
                                1,
                                bridge.elapsed_session_secs(),
                                seq,
                                &fr.jpeg_bytes,
                            );
                            let _ = bridge.send_ws_binary(bin);
                            if spawn_async_perception_refresh(
                                &ocr_busy,
                                &bridge,
                                &app,
                                fr.bgra_bytes,
                                cap_meta,
                            ) {
                                last_ocr_hwnd = cap_meta.fg_hwnd;
                                last_ocr_at = Instant::now();
                            }
                            let _ = bridge.send_ws_json(json!({
                                "type": "media.frame.result",
                                "data": { "request_id": req_id, "ok": true, "seq": seq }
                            }));
                        }
                        Err(_) => {
                            let _ = bridge.send_ws_json(json!({
                                "type": "media.frame.result",
                                "data": { "request_id": req_id, "ok": false }
                            }));
                        }
                    }
                }

                let busy = bridge.task_busy_atomic.load(Ordering::Relaxed);
                let interval = if busy {
                    Duration::from_millis(140)
                } else {
                    Duration::from_millis(550)
                };

                let (mode, disp, edge, qual) = {
                    let c = bridge.capture_cfg.lock().unwrap_or_else(|e| e.into_inner());
                    (c.mode.clone(), c.display, c.max_edge, c.jpeg_quality)
                };

                if let Ok(fr) = capture_screen_with_fallback(&mut dxgi_slot, &mode, disp, edge, qual)
                {
                    if fr.backend != last_backend_reported {
                        last_backend_reported = fr.backend.to_string();
                        bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner()).capture_backend =
                            last_backend_reported.clone();
                        emit_snapshot(&app, &bridge);
                    }

                    let (ratio, rect) = compute_grid_diff(
                        prev_grid.as_ref(),
                        &fr.gray_grid,
                        fr.mapping.frame_w,
                        fr.mapping.frame_h,
                    );
                    let min_ratio = if busy { 0.012 } else { 0.028 };
                    let heartbeat_due = last_sent_at.elapsed() >= Duration::from_millis(4500);

                    if prev_grid.is_none() || ratio >= min_ratio || heartbeat_due {
                        seq = seq.wrapping_add(1).max(1);
                        prev_grid = Some(fr.gray_grid);
                        last_sent_at = Instant::now();
                        let cap_meta = bridge.record_captured_frame(seq, fr.mapping, Some(fr.gray_grid));

                        let bin = pack_media_packet(
                            1,
                            bridge.elapsed_session_secs(),
                            seq,
                            &fr.jpeg_bytes,
                        );
                        if bridge.send_ws_binary(bin).is_ok() {
                            let _ = bridge.send_ws_json(json!({
                                "type": "media.frame.meta",
                                "data": {
                                    "seq": seq,
                                    "width": fr.mapping.frame_w,
                                    "height": fr.mapping.frame_h,
                                    "display": disp,
                                    "change_ratio": (ratio * 10000.0).round() / 10000.0,
                                    "change_rect": rect
                                }
                            }));
                        }
                        if should_refresh_ocr_on_frame(
                            last_ocr_hwnd,
                            cap_meta.fg_hwnd,
                            ratio,
                            last_ocr_at.elapsed().as_millis() as u64,
                        ) && spawn_async_perception_refresh(
                            &ocr_busy,
                            &bridge,
                            &app,
                            fr.bgra_bytes,
                            cap_meta,
                        ) {
                            last_ocr_hwnd = cap_meta.fg_hwnd;
                            last_ocr_at = Instant::now();
                        }
                    }
                }

                thread::sleep(interval);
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
        let uia_text = format_uia_context(&uia_anchors);
        crate::fast_engine::global_session_preparer()
            .store_snapshot(foreground_window_title(), uia_anchors);
        let ocr_len = markers.len();
        let som_text = format_som_context(&markers);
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
        let _ = ocr_bridge.send_ws_json(json!({
            "type": "client.state",
            "data": {
                "uia_markers": uia_text,
                "ocr_markers": som_text
            }
        }));
        ocr_flag.store(false, Ordering::Release);
    });
    true
}

fn emit_snapshot(app: &AppHandle, bridge: &SessionBridge) {
    let snap = bridge.current_snapshot();
    let _ = app.emit_to("island", "island://state", snap);
}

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

async fn handle_brain_event(
    app: &AppHandle,
    bridge: &Arc<SessionBridge>,
    task_ring: &mut VecDeque<TaskEntry>,
    etype: &str,
    d: &Value,
    tx: &mpsc::UnboundedSender<WsOutPacket>,
) {
    match etype {
        "session.created" => {
            bridge.task_busy_atomic.store(false, Ordering::Relaxed);
            let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.connected = true;
            snap.session_id = d
                .get("session")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            snap.active_task.clear();
            let (ph, lbl) = if snap.live_mic {
                ("idle", "LISTENING".to_string())
            } else {
                ("paused", "PAUSED".to_string())
            };
            snap.phase = ph.into();
            snap.status_label = lbl;
            drop(snap);
            emit_snapshot(app, bridge);
        }
        "live.state" => {
            let on = d.get("on").and_then(Value::as_bool).unwrap_or(false);
            bridge.live_mic_atomic.store(on, Ordering::Relaxed);
            if !on {
                bridge.tts.stop();
            }
            let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.live_mic = on;
            if !on && (snap.phase == "idle" || snap.phase == "hearing") {
                snap.phase = "paused".into();
                snap.status_label = "PAUSED".into();
            } else if on && snap.phase == "paused" {
                snap.phase = "idle".into();
                snap.status_label = "LISTENING".into();
            }
            drop(snap);
            emit_snapshot(app, bridge);
        }
        "computer.label.updated" => {
            let raw_lbl = d
                .get("detail")
                .and_then(Value::as_str)
                .or_else(|| d.get("label").and_then(Value::as_str))
                .unwrap_or("Listening");
            let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            let (ph, norm_lbl) = map_label_to_phase(raw_lbl, snap.live_mic);
            bridge
                .task_busy_atomic
                .store(ph == "working" || ph == "thinking", Ordering::Relaxed);
            snap.phase = ph.into();
            snap.status_label = norm_lbl;
            drop(snap);
            emit_snapshot(app, bridge);
        }
        "live.activity" => {
            let active = d.get("active").and_then(Value::as_bool).unwrap_or(false);
            if active {
                bridge.tts.stop();
            }
            let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            if active {
                snap.phase = "hearing".into();
                snap.status_label = "HEARING".into();
            } else if snap.phase == "hearing" {
                snap.phase = if snap.live_mic { "idle".into() } else { "paused".into() };
                snap.status_label = if snap.live_mic { "LISTENING".into() } else { "PAUSED".into() };
            }
            drop(snap);
            emit_snapshot(app, bridge);
        }
        "live.transcript" => {
            let txt = d.get("text").and_then(Value::as_str).unwrap_or("").trim();
            let is_final = d.get("final").and_then(Value::as_bool).unwrap_or(false);
            if !txt.is_empty() {
                let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                snap.transcript = txt.to_string();
                snap.transcript_final = is_final;
                if !is_final {
                    snap.phase = "hearing".into();
                    snap.status_label = "HEARING".into();
                }
                drop(snap);
                emit_snapshot(app, bridge);
            }
        }
        "say" => {
            let txt = d.get("text").and_then(Value::as_str).unwrap_or("").trim();
            if !txt.is_empty() {
                {
                    let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                    snap.bubble_text = txt.to_string();
                }
                if !txt.starts_with("Opening ") {
                    bridge.tts.speak(txt);
                }
                let _ = app.emit_to("island", "island://bubble", json!({ "text": txt, "kind": "reply" }));
                emit_snapshot(app, bridge);
            }
        }
        "error" => {
            let msg = d.get("message").and_then(Value::as_str).unwrap_or("").trim();
            if !msg.is_empty() {
                {
                    let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                    snap.bubble_text = msg.to_string();
                }
                let _ = app.emit_to("island", "island://bubble", json!({ "text": msg, "kind": "error" }));
                emit_snapshot(app, bridge);
            }
        }
        "task.updated" | "task.outcome" => {
            let tid = d
                .get("task_id")
                .and_then(|v| {
                    v.as_str()
                        .map(String::from)
                        .or_else(|| v.as_i64().map(|n| n.to_string()))
                })
                .unwrap_or_default();
            if !tid.is_empty() {
                let title = d.get("title").and_then(Value::as_str).unwrap_or("").to_string();
                let state = d.get("state").and_then(Value::as_str).unwrap_or("active").to_string();
                let outcome = d.get("outcome").and_then(Value::as_str).unwrap_or("").to_string();
                let note = d
                    .get("notes")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.last())
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();

                if let Some(existing) = task_ring.iter_mut().find(|t| t.task_id == tid) {
                    if !title.is_empty() {
                        existing.title = title;
                    }
                    existing.state = state.clone();
                    if !outcome.is_empty() {
                        existing.outcome = outcome;
                    }
                    if !note.is_empty() {
                        existing.note = note;
                    }
                } else {
                    if task_ring.len() >= 30 {
                        task_ring.pop_back();
                    }
                    task_ring.push_front(TaskEntry {
                        task_id: tid,
                        title,
                        state: state.clone(),
                        outcome,
                        note,
                    });
                }

                let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                snap.tasks = task_ring.iter().cloned().collect();
                if let Some(active) = task_ring.iter().find(|t| t.state == "active") {
                    bridge.task_busy_atomic.store(true, Ordering::Relaxed);
                    snap.active_task = active.title.clone();
                    snap.phase = "working".into();
                    snap.status_label = "WORKING".into();
                } else {
                    bridge.task_busy_atomic.store(false, Ordering::Relaxed);
                    snap.active_task.clear();
                }
                drop(snap);
                emit_snapshot(app, bridge);
            }
        }
        "ink.draw" => {
            let _ = app.emit_to("overlay", "overlay://ink", d.clone());
        }
        "cursor.move" => {
            let _ = app.emit_to("overlay", "overlay://cursor", d.clone());
        }
        "touch.ripple" => {
            let _ = app.emit_to("overlay", "overlay://ripple", d.clone());
        }
        "media.frame.request" => {
            let req_id = d
                .get("request_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let sent = if let Some(ftx) = bridge.fresh_req_tx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                ftx.send(req_id.clone()).is_ok()
            } else {
                false
            };
            if !sent {
                let _ = tx.send(WsOutPacket::Text(
                    json!({
                        "type": "media.frame.result",
                        "data": { "request_id": req_id, "ok": false }
                    })
                    .to_string(),
                ));
            }
        }
        "computer.commands" => {
            let batch_frame_seq = d
                .get("frame_seq")
                .and_then(Value::as_u64)
                .map(|v| v as u32);
            let cur_mode = bridge.current_snapshot().interaction_mode;
            let force_dry = cur_mode != "drive";
            let mut results = Vec::new();
            if let Some(cmds) = d.get("cmds").and_then(Value::as_array) {
                for item in cmds {
                    let cid = item
                        .get("cmd_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let mut line = item
                        .get("line")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let is_dry = force_dry || item.get("mode").and_then(Value::as_str) == Some("dry-run");
                    let item_frame_seq = item
                        .get("frame_seq")
                        .or_else(|| item.get("seq"))
                        .and_then(Value::as_u64)
                        .map(|v| v as u32)
                        .or(batch_frame_seq);
                    let frame_meta = bridge.lookup_frame_meta(item_frame_seq);
                    let mapping = frame_meta
                        .map(|m| m.mapping)
                        .or_else(|| *bridge.latest_mapping.lock().unwrap_or_else(|e| e.into_inner()));

                    let t0 = Instant::now();
                    let mut blocked_reason: Option<String> = None;
                    let cur_hwnd = foreground_window_hwnd();
                    let latest_seq = bridge.latest_frame_seq.load(Ordering::Acquire);

                    if !is_dry && is_stale_guarded_pointer_cmd(&line) {
                        if let Err(stale_err) = check_stale_click(
                            item_frame_seq,
                            frame_meta,
                            latest_seq,
                            cur_hwnd,
                            STALE_CLICK_MAX_AGE_MS,
                            STALE_CLICK_MAX_SEQ_LAG,
                        ) {
                            blocked_reason = Some(stale_err);
                        }
                    }

                    let mut target_xy = item.get("target").and_then(|tgt| {
                        Some((tgt.get("x")?.as_f64()?, tgt.get("y")?.as_f64()?))
                    }).or_else(|| {
                        let mut parts = line.split_whitespace();
                        let verb = parts.next()?.to_ascii_lowercase();
                        if matches!(verb.as_str(), "click" | "double" | "double_click" | "right_click" | "move" | "hover" | "middle_click") {
                            let x = parts.next()?.parse::<f64>().ok()?;
                            let y = parts.next()?.parse::<f64>().ok()?;
                            Some((x, y))
                        } else {
                            None
                        }
                    });

                    let mut active_mapping = mapping;
                    let mut rewrite_note: Option<String> = None;
                    if blocked_reason.is_none() && !is_dry && is_stale_guarded_pointer_cmd(&line) {
                        let latest_meta = bridge.latest_frame_meta();
                        if let Err(region_err) = check_local_region_stale(
                            frame_meta.as_ref(),
                            latest_meta.as_ref(),
                            target_xy,
                        ) {
                            blocked_reason = Some(region_err);
                        }
                    }

                    if blocked_reason.is_none() {
                        if let Some(map) = active_mapping {
                            let ocr_cache = bridge.latest_ocr.lock().unwrap_or_else(|e| e.into_inner()).clone();
                            let first_try = rewrite_pointer_with_ocr(
                                &line,
                                target_xy,
                                &ocr_cache,
                                cur_hwnd,
                                map,
                                OCR_SNAP_MAX_DIST_PX,
                            );
                            match first_try {
                                Ok(out) => {
                                    line = out.line;
                                    rewrite_note = out.note;
                                    if out.target_xy.is_some() {
                                        target_xy = out.target_xy;
                                    }
                                }
                                Err(ocr_err) if line.trim().to_ascii_lowercase().starts_with("click_text ") => {
                                    // Cache miss (e.g. context menu just opened): run one on-demand fresh capture + WinRT OCR
                                    let (cap_mode, cap_disp, cap_edge, cap_qual) = {
                                        let c = bridge.capture_cfg.lock().unwrap_or_else(|e| e.into_inner());
                                        (c.mode.clone(), c.display, c.max_edge, c.jpeg_quality)
                                    };
                                    let fresh_ocr = tokio::task::spawn_blocking(move || {
                                        let mut slot: Option<DxgiScreenCapturer> = None;
                                        let fr = capture_screen_with_fallback(
                                            &mut slot, &cap_mode, cap_disp, cap_edge, cap_qual,
                                        )?;
                                        let markers = if !fr.bgra_bytes.is_empty() {
                                            extract_som_markers_from_bgra(
                                                &fr.bgra_bytes,
                                                fr.mapping.frame_w,
                                                fr.mapping.frame_h,
                                                48,
                                            )
                                        } else {
                                            extract_som_markers_from_jpeg(&fr.jpeg_bytes, 48)
                                        };
                                        Ok::<(FrameMapping, [i16; GRID_W * GRID_H], Vec<OcrMarker>), String>((
                                            fr.mapping,
                                            fr.gray_grid,
                                            markers,
                                        ))
                                    })
                                    .await
                                    .ok()
                                    .and_then(Result::ok);

                                    if let Some((fresh_map, fresh_grid, fresh_markers)) = fresh_ocr {
                                        let next_seq = bridge.latest_frame_seq.load(Ordering::Acquire).wrapping_add(1).max(1);
                                        let fresh_meta = bridge.record_captured_frame(next_seq, fresh_map, Some(fresh_grid));
                                        let fresh_cache = OcrAnchorCache {
                                            seq: fresh_meta.seq,
                                            fg_hwnd: fresh_meta.fg_hwnd,
                                            frame_w: fresh_map.frame_w,
                                            frame_h: fresh_map.frame_h,
                                            markers: fresh_markers,
                                        };
                                        *bridge.latest_ocr.lock().unwrap_or_else(|e| e.into_inner()) = fresh_cache.clone();
                                        active_mapping = Some(fresh_map);
                                        match rewrite_pointer_with_ocr(
                                            &line,
                                            target_xy,
                                            &fresh_cache,
                                            fresh_meta.fg_hwnd,
                                            fresh_map,
                                            OCR_SNAP_MAX_DIST_PX,
                                        ) {
                                            Ok(out) => {
                                                line = out.line;
                                                rewrite_note = out.note;
                                                if out.target_xy.is_some() {
                                                    target_xy = out.target_xy;
                                                }
                                            }
                                            Err(retry_err) => {
                                                blocked_reason = Some(retry_err);
                                            }
                                        }
                                    } else {
                                        blocked_reason = Some(ocr_err);
                                    }
                                }
                                Err(ocr_err) => {
                                    blocked_reason = Some(ocr_err);
                                }
                            }
                        }
                    }

                    if blocked_reason.is_none() {
                        if let (Some(map), Some((tx_px, ty_px))) = (active_mapping, target_xy) {
                            let nx = (tx_px / (map.frame_w.max(1) as f64)).clamp(0.0, 1.0);
                            let ny = (ty_px / (map.frame_h.max(1) as f64)).clamp(0.0, 1.0);
                            let verb_head = line.split_whitespace().next().unwrap_or("move");
                            let _ = app.emit_to(
                                "overlay",
                                "overlay://cursor",
                                json!({ "nx": nx, "ny": ny, "verb": verb_head }),
                            );
                            if (is_dry || bridge.current_snapshot().confirm_high_risk)
                                && matches!(verb_head, "click" | "double" | "double_click" | "right_click")
                            {
                                let _ = app.emit_to(
                                    "overlay",
                                    "overlay://preview-click",
                                    json!({
                                        "nx": nx,
                                        "ny": ny,
                                        "verb": verb_head,
                                        "preview_ms": 250
                                    }),
                                );
                            }
                        }
                    }
                    if blocked_reason.is_none() && !is_dry && bridge.current_snapshot().confirm_high_risk {
                        let fg_title = foreground_window_title();
                        if let Some((risk_title, risk_detail)) = assess_command_risk(&line, &fg_title) {
                            let seq = bridge.confirm_seq.fetch_add(1, Ordering::Relaxed);
                            let confirm_id = format!("cfm_{seq}");
                            let (c_tx, c_rx) = oneshot::channel::<bool>();
                            bridge
                                .pending_confirms
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(confirm_id.clone(), c_tx);

                            let _ = app.emit_to(
                                "island",
                                "island://confirm-request",
                                json!({
                                    "confirm_id": confirm_id,
                                    "title": risk_title,
                                    "detail": risk_detail,
                                    "command": line,
                                    "window_title": fg_title,
                                    "timeout_secs": 15
                                }),
                            );

                            let approved = match tokio::time::timeout(Duration::from_secs(15), c_rx).await {
                                Ok(Ok(val)) => val,
                                _ => {
                                    bridge.pending_confirms.lock().unwrap_or_else(|e| e.into_inner()).remove(&confirm_id);
                                    false
                                }
                            };
                            let _ = app.emit_to(
                                "island",
                                "island://confirm-clear",
                                json!({ "confirm_id": confirm_id }),
                            );
                            if !approved {
                                blocked_reason = Some(format!(
                                    "高危操作已取消（{risk_title}）：用户拒绝或确认超时"
                                ));
                            }
                        }
                    }

                    let is_right_click_cmd = {
                        let low = line.trim().to_ascii_lowercase();
                        low.starts_with("right_click ")
                            || (low.starts_with("click ") && low.split_whitespace().nth(3) == Some("right"))
                    };
                    let req_rev = item.get("revision").and_then(Value::as_u64);
                    let req_gen = item
                        .get("intent_generation")
                        .or_else(|| item.get("generation"))
                        .and_then(Value::as_u64);
                    let req_takeover_epoch = item.get("takeover_epoch").and_then(Value::as_u64);
                    if blocked_reason.is_none() && !is_dry {
                        if let Err(gate_err) = validate_dispatch_gates(
                            req_rev,
                            req_gen,
                            req_takeover_epoch,
                            crate::rust_brain::global_revision_controller(),
                            crate::win_input::current_takeover_epoch(),
                            crate::win_input::needs_reobserve(),
                            current_input_state(),
                        ) {
                            blocked_reason = Some(gate_err);
                        }
                    }

                    let exec_res = if let Some(reason) = blocked_reason {
                        Err(reason)
                    } else {
                        // Single DesktopInputLock RAII guard with double-check inside lock
                        let _input_lease = bridge.desktop_input_lock.lock().await;
                        if !is_dry {
                            if let Err(gate_err) = validate_dispatch_gates(
                                req_rev,
                                req_gen,
                                req_takeover_epoch,
                                crate::rust_brain::global_revision_controller(),
                                crate::win_input::current_takeover_epoch(),
                                crate::win_input::needs_reobserve(),
                                current_input_state(),
                            ) {
                                Err(format!("{gate_err} (inside lock)"))
                            } else {
                                tokio::task::spawn_blocking(move || {
                                    let res = execute_wire_command(&line, active_mapping, false);
                                    let _ = release_all_inputs_and_verify();
                                    res
                                })
                                .await
                                .unwrap_or_else(|e| Err(format!("join error: {e}")))
                            }
                        } else {
                            tokio::task::spawn_blocking(move || execute_wire_command(&line, active_mapping, true))
                                .await
                                .unwrap_or_else(|e| Err(format!("join error: {e}")))
                        }
                    };
                    let exec_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;

                    match exec_res {
                        Ok(()) => {
                            if !is_dry && is_right_click_cmd {
                                let b_refresh = bridge.clone();
                                tokio::spawn(async move {
                                    tokio::time::sleep(Duration::from_millis(140)).await;
                                    if let Some(ftx) = b_refresh.fresh_req_tx.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                                        let _ = ftx.send("auto_post_right_click".to_string());
                                    }
                                });
                            }
                            let mut entry = json!({
                                "cmd_id": cid,
                                "ok": true,
                                "error": Value::Null,
                                "exec_ms": exec_ms
                            });
                            if let Some(note) = rewrite_note {
                                entry["note"] = Value::String(note);
                            }
                            results.push(entry);
                        }
                        Err(err_msg) => {
                            if err_msg.contains("Windows UIPI") {
                                let _ = app.emit_to(
                                    "island",
                                    "island://bubble",
                                    json!({
                                        "text": "目标窗口为管理员权限 (Windows UIPI 拦截)，可在设置面板点击「管理员重启」接管。",
                                        "kind": "error"
                                    }),
                                );
                            }
                            results.push(json!({
                                "cmd_id": cid,
                                "ok": false,
                                "error": err_msg,
                                "exec_ms": exec_ms
                            }));
                        }
                    }
                }
            }
            let _ = tx.send(WsOutPacket::Text(
                json!({
                    "type": "computer.command.results",
                    "data": { "results": results }
                })
                .to_string(),
            ));
        }
        _ => {}
    }
}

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

pub fn is_stale_guarded_pointer_cmd(line: &str) -> bool {
    let verb = line
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        verb.as_str(),
        "click" | "double" | "double_click" | "right_click" | "drag" | "click_text"
    )
}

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
