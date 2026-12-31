#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod action_parser;
mod app_compat;
mod audio_io;
mod bench;
mod brain_supervisor;
mod cad_draw_engine;
mod dpapi_store;
mod draft_stream;
mod dxgi_capture;
mod fast_engine;
mod image_vectorizer;
mod llm_client;
mod macro_engine;
mod mcp_server;
mod memory_store;
mod office_engine;
mod ort_engine;
mod realtime_voice;
mod rust_brain;
mod session_bridge;
mod smart_crops;
mod task_cache;
mod win32_island;
mod win_input;
mod win_uia;
mod winrt_ocr;

use std::env;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use serde_json::{json, Map, Value};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{
    AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, Position, Size, WebviewUrl,
    WebviewWindowBuilder,
};

use brain_supervisor::BrainSupervisor;
use dpapi_store::{load_local_settings, save_local_settings};
use llm_client::DirectLlmConfig;
use macro_engine::{default_macros_path, match_local_macro, record_macro_failure};
use rust_brain::{
    authorize_action_envelope, classify_courtesy_utterance, global_revision_controller,
    route_typed_local_fast_path, run_standalone_rust_goal, run_watch_sentinel,
    should_delegate_to_python_sidecar, ActionEnvelope, TypedLocalOp, UtteranceCourtesyClass,
};
use session_bridge::{assess_command_risk, spawn_session_worker, IslandSnapshot, SessionBridge};
use win32_island::{
    acquire_single_instance, configure_floating_window, focus_island_window,
    foreground_window_title, is_elevated_admin, primary_screen_physical_size,
    relaunch_self_as_admin, restore_system_cursors_watchdog, set_window_capture_stealth,
    spawn_hit_test_and_hotkey_workers, virtual_screen_physical_bounds, window_dpi_scale,
    IslandHitBox, ISLAND_STAGE_HEIGHT, ISLAND_STAGE_WIDTH,
};
use win_input::execute_wire_command;

struct AppContext {
    bridge: Arc<SessionBridge>,
    hit_box: Arc<IslandHitBox>,
    island_hwnd: isize,
    overlay_hwnd: isize,
}

#[tauri::command]
fn get_island_snapshot(state: tauri::State<'_, AppContext>) -> IslandSnapshot {
    state.bridge.current_snapshot()
}

#[tauri::command]
fn update_capsule_bounds(
    width: i32,
    height: i32,
    top: i32,
    pinned_open: bool,
    state: tauri::State<'_, AppContext>,
) {
    state
        .hit_box
        .width_logical
        .store(width.clamp(120, ISLAND_STAGE_WIDTH), Ordering::Relaxed);
    state
        .hit_box
        .height_logical
        .store(height.clamp(28, ISLAND_STAGE_HEIGHT), Ordering::Relaxed);
    state
        .hit_box
        .top_logical
        .store(top.clamp(0, 64), Ordering::Relaxed);
    state
        .hit_box
        .pinned_open
        .store(pinned_open, Ordering::Relaxed);
}

#[tauri::command]
async fn send_user_text(
    text: String,
    app: AppHandle,
    state: tauri::State<'_, AppContext>,
) -> Result<(), String> {
    let clean = text.trim().to_string();
    if clean.is_empty() {
        return Ok(());
    }

    // 0. 盯屏模式：启动零成本 WinRT OCR 视觉哨兵（0 Token / 0 VRAM）
    let snap = state.bridge.current_snapshot();
    if snap.interaction_mode == "watch" {
        let app_bg = app.clone();
        let bridge_bg = state.bridge.clone();
        tauri::async_runtime::spawn(async move {
            run_watch_sentinel(app_bg, bridge_bg, clean).await;
        });
        return Ok(());
    }

    // 0.5 纯礼貌语不打断 + Typed Local Fast Path（Hybrid 与 Standalone 统一生效，零模型调用，仍走 Rust Safety Gate）
    if matches!(
        classify_courtesy_utterance(&clean),
        UtteranceCourtesyClass::PureCourtesy
    ) {
        let _ = app.emit_to(
            "island",
            "island://bubble",
            json!({ "text": "收到，继续保持当前状态", "kind": "reply" }),
        );
        return Ok(());
    }
    let cur_ep = win_input::current_takeover_epoch();
    if let Some(local_op) = route_typed_local_fast_path(
        &clean,
        cur_ep,
        cur_ep,
        win_input::needs_reobserve(),
    ) {
        let ctrl = global_revision_controller();
        match local_op {
            TypedLocalOp::CancelActiveTask => {
                let _ = ctrl.cancel_active_task();
                let _ = state.bridge.stop_active();
                let _ = app.emit_to(
                    "island",
                    "island://bubble",
                    json!({ "text": "极速停止：已取消当前任务", "kind": "reply" }),
                );
                let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
                return Ok(());
            }
            TypedLocalOp::PauseActiveTask => {
                ctrl.pause();
                let _ = app.emit_to(
                    "island",
                    "island://bubble",
                    json!({ "text": "极速暂停：当前任务已挂起", "kind": "reply" }),
                );
                let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
                return Ok(());
            }
            other => {
                if let Some(wire_cmd) = other.to_wire_command() {
                    let (tid, rev, gen) = ctrl.begin_new_task_with_generation();
                    let is_dry = snap.interaction_mode != "drive";
                    let fg = foreground_window_title();
                    let env = ActionEnvelope {
                        action_id: 1,
                        task_id: tid,
                        revision: rev,
                        intent_generation: gen,
                        takeover_epoch: cur_ep,
                        action: action_parser::ParsedAction::Wire(wire_cmd.to_string()),
                    };
                    if authorize_action_envelope(ctrl, &env, !is_dry && snap.confirm_high_risk, &fg)
                        .is_ok()
                    {
                        let mapping = *state.bridge.latest_mapping.lock().unwrap_or_else(|e| e.into_inner());
                        let cmd_owned = wire_cmd.to_string();
                        let res = tokio::task::spawn_blocking(move || {
                            let _ = win_input::safe_initialize_input_state();
                            let r = execute_wire_command(&cmd_owned, mapping, is_dry);
                            let _ = win_input::release_all_inputs_and_verify();
                            r
                        })
                        .await
                        .unwrap_or_else(|e| Err(format!("fast path join error: {e}")));
                        if res.is_ok() {
                            let label = if is_dry {
                                format!("极速预览（指引模式）：{wire_cmd}")
                            } else {
                                format!("极速执行：{wire_cmd}")
                            };
                            let _ = app.emit_to(
                                "island",
                                "island://bubble",
                                json!({ "text": label, "kind": "reply" }),
                            );
                            let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    // 1. 纯 Rust 本地 Macro 快路径（仅 drive 模式且无高危动作时直接毫秒级回放）
    if snap.interaction_mode == "drive" {
        let macros_path = default_macros_path();
        if let Some(entry) = match_local_macro(&macros_path, &clean, 2) {
            let fg_title = foreground_window_title();
            let has_risk = snap.confirm_high_risk
                && entry
                    .actions
                    .iter()
                    .any(|cmd| assess_command_risk(cmd, &fg_title).is_some());
            if !has_risk {
                let mapping = *state.bridge.latest_mapping.lock().unwrap_or_else(|e| e.into_inner());
                let actions = entry.actions.clone();
                let replay_ok = tokio::task::spawn_blocking(move || {
                    if win_input::current_input_state() == win_input::InputState::Unknown {
                        let _ = win_input::safe_initialize_input_state();
                    }
                    for line in actions {
                        let r = execute_wire_command(&line, mapping, false);
                        let _ = win_input::release_all_inputs_and_verify();
                        if r.is_err() {
                            return false;
                        }
                    }
                    true
                })
                .await
                .unwrap_or(false);

                if replay_ok {
                    let _ = app.emit_to(
                        "island",
                        "island://bubble",
                        json!({
                            "text": format!("已通过本地快捷技能执行：{}", entry.raw_goal),
                            "kind": "reply"
                        }),
                    );
                    let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
                    return Ok(());
                }
                record_macro_failure(&macros_path, &entry.goal_key);
            }
        }
    }

    // 2. 双脑智能路由：默认 rust_first（日常桌面指令走纯 Rust 快引擎，CAD/PPT/Office/代码/MCP 委派 Python Sidecar）；
    //    若本地设置 execution_engine = "hybrid_legacy"，则保持原样先走 Python Brain WebSocket。
    let settings = load_local_settings(&state.bridge.supervisor.data_dir);
    let execution_engine = settings
        .get("execution_engine")
        .and_then(Value::as_str)
        .unwrap_or("rust_first");
    let use_rust_first =
        execution_engine != "hybrid_legacy" && !should_delegate_to_python_sidecar(&clean);

    if use_rust_first {
        if let Some(llm_cfg) = DirectLlmConfig::from_settings(&settings) {
            let app_bg = app.clone();
            let bridge_bg = state.bridge.clone();
            tauri::async_runtime::spawn(async move {
                if let Err(err) =
                    run_standalone_rust_goal(app_bg.clone(), bridge_bg, llm_cfg, clean).await
                {
                    let _ = app_bg.emit_to(
                        "island",
                        "island://bubble",
                        json!({ "text": err, "kind": "error" }),
                    );
                }
            });
            let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
            return Ok(());
        }
    }

    match state.bridge.submit_text(&clean) {
        Ok(()) => {
            let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
            Ok(())
        }
        Err(ws_err) => {
            if let Some(llm_cfg) = DirectLlmConfig::from_settings(&settings) {
                let app_bg = app.clone();
                let bridge_bg = state.bridge.clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(err) =
                        run_standalone_rust_goal(app_bg.clone(), bridge_bg, llm_cfg, clean).await
                    {
                        let _ = app_bg.emit_to(
                            "island",
                            "island://bubble",
                            json!({ "text": err, "kind": "error" }),
                        );
                    }
                });
                return Ok(());
            }
            Err(ws_err)
        }
    }
}

#[tauri::command]
async fn probe_llm_endpoint(base_url: String, api_key: String, model: String) -> Result<Value, String> {
    let candidates = llm_client::build_protocol_probe_candidates(&base_url);
    if candidates.is_empty() {
        return Err("empty base_url".into());
    }
    let http = fast_engine::shared_llm_http_client();

    for cand in candidates {
        let req = match cand.protocol {
            llm_client::ApiProtocolKind::AnthropicMessages => http
                .post(&cand.url)
                .header("x-api-key", &api_key)
                .header("anthropic-version", "2023-06-01")
                .json(&json!({
                    "model": if model.is_empty() { "claude-3-5-sonnet-latest" } else { &model },
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "hi"}]
                })),
            llm_client::ApiProtocolKind::OpenAiResponses => http
                .post(&cand.url)
                .bearer_auth(&api_key)
                .json(&json!({
                    "model": if model.is_empty() { "gpt-4o-mini" } else { &model },
                    "input": "hi",
                    "max_output_tokens": 1
                })),
            llm_client::ApiProtocolKind::OpenAiChatCompletions => http
                .post(&cand.url)
                .bearer_auth(&api_key)
                .json(&json!({
                    "model": if model.is_empty() { "deepseek-chat" } else { &model },
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "hi"}]
                })),
        };
        if let Ok(resp) = req.send().await {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            if llm_client::classify_probe_response(cand.protocol, status, &body) {
                return Ok(json!({
                    "ok": true,
                    "protocol": format!("{:?}", cand.protocol),
                    "url": cand.url,
                    "status": status
                }));
            }
        }
    }
    Ok(json!({ "ok": false, "error": "no_compatible_protocol_detected" }))
}

#[tauri::command]
fn toggle_live_mic(
    enabled: bool,
    app: AppHandle,
    state: tauri::State<'_, AppContext>,
) -> Result<(), String> {
    state.bridge.set_live_mic(enabled)?;
    let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
    Ok(())
}

#[tauri::command]
fn set_tts_voice(
    enabled: bool,
    app: AppHandle,
    state: tauri::State<'_, AppContext>,
) -> bool {
    state.bridge.set_tts_enabled(enabled);
    let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
    enabled
}

#[tauri::command]
fn set_interaction_mode(
    mode: String,
    app: AppHandle,
    state: tauri::State<'_, AppContext>,
) -> String {
    let applied = state.bridge.set_interaction_mode(&mode);
    let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
    applied
}

#[tauri::command]
fn set_high_risk_confirm(
    enabled: bool,
    app: AppHandle,
    state: tauri::State<'_, AppContext>,
) -> bool {
    let applied = state.bridge.set_confirm_high_risk(enabled);
    let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
    applied
}

#[tauri::command]
fn resolve_high_risk_confirm(
    confirm_id: String,
    approved: bool,
    state: tauri::State<'_, AppContext>,
) -> bool {
    state.bridge.resolve_confirm(&confirm_id, approved)
}

#[tauri::command]
fn set_hud_visible(
    enabled: bool,
    app: AppHandle,
    state: tauri::State<'_, AppContext>,
) -> bool {
    let applied = state.bridge.set_show_hud(enabled);
    let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
    applied
}

#[tauri::command]
fn stop_active_task(app: AppHandle, state: tauri::State<'_, AppContext>) -> Result<(), String> {
    let _ = state.bridge.stop_active();
    let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
    Ok(())
}

#[tauri::command]
fn clear_screen_ink(app: AppHandle) {
    let _ = app.emit_to(
        "overlay",
        "overlay://ink",
        json!({ "shape": "clear", "params": {} }),
    );
}

#[tauri::command]
fn set_capture_stealth(
    enabled: bool,
    app: AppHandle,
    state: tauri::State<'_, AppContext>,
) -> bool {
    state.hit_box.capture_stealth.store(enabled, Ordering::Relaxed);
    set_window_capture_stealth(state.island_hwnd, enabled);
    set_window_capture_stealth(state.overlay_hwnd, enabled);
    {
        let mut snap = state.bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
        snap.capture_stealth = enabled;
    }
    let mut patch = Map::new();
    patch.insert("capture_stealth".into(), Value::Bool(enabled));
    let _ = save_local_settings(&state.bridge.supervisor.data_dir, &patch);
    let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
    enabled
}

#[tauri::command]
async fn fetch_brain_config(state: tauri::State<'_, AppContext>) -> Result<Value, String> {
    let resp = state
        .bridge
        .http
        .get(state.bridge.supervisor.config_url())
        .send()
        .await
        .map_err(|e| format!("Failed to reach Brain /v1/config: {e}"))?;
    resp.json::<Value>()
        .await
        .map_err(|e| format!("Invalid /v1/config JSON: {e}"))
}

#[tauri::command]
async fn save_brain_config(
    payload: Value,
    state: tauri::State<'_, AppContext>,
) -> Result<Value, String> {
    // Persist locally with Windows DPAPI encryption for API tokens
    let mut disk_patch = Map::new();
    if let Some(llm) = payload.get("llm").and_then(Value::as_object) {
        if let Some(u) = llm.get("base_url").and_then(Value::as_str) {
            disk_patch.insert("url".into(), Value::String(u.to_string()));
        }
        if let Some(m) = llm.get("model").and_then(Value::as_str) {
            disk_patch.insert("model".into(), Value::String(m.to_string()));
        }
        if let Some(k) = llm.get("api_key").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            disk_patch.insert("token".into(), Value::String(k.to_string()));
        }
    }
    if let Some(asr) = payload.get("asr").and_then(Value::as_object) {
        if let Some(m) = asr.get("mode").and_then(Value::as_str) {
            disk_patch.insert("asr_mode".into(), Value::String(m.to_string()));
        }
        if let Some(l) = asr.get("language").and_then(Value::as_str) {
            disk_patch.insert("asr_language".into(), Value::String(l.to_string()));
        }
    }
    if let Some(cap) = payload.get("capture").and_then(Value::as_object) {
        if let Some(m) = cap.get("mode").and_then(Value::as_str) {
            disk_patch.insert("capture_mode".into(), Value::String(m.to_string()));
            state.bridge.capture_cfg.lock().unwrap_or_else(|e| e.into_inner()).mode = m.to_string();
        }
    }
    let _ = save_local_settings(&state.bridge.supervisor.data_dir, &disk_patch);

    let resp = state
        .bridge
        .http
        .post(state.bridge.supervisor.config_url())
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("Failed to update Brain /v1/config: {e}"))?;
    resp.json::<Value>()
        .await
        .map_err(|e| format!("Invalid /v1/config response: {e}"))
}

#[tauri::command]
async fn unload_aispeech_vram(state: tauri::State<'_, AppContext>) -> Result<Value, String> {
    let resp = state
        .bridge
        .http
        .post(state.bridge.supervisor.config_url())
        .json(&json!({ "asr": { "unload_aispeech": true } }))
        .send()
        .await
        .map_err(|e| format!("Failed to request VRAM unload: {e}"))?;
    resp.json::<Value>()
        .await
        .map_err(|e| format!("Invalid /v1/config response: {e}"))
}

#[tauri::command]
fn restart_as_admin(app: AppHandle, state: tauri::State<'_, AppContext>) -> Result<(), String> {
    state.bridge.stop_workers.store(true, Ordering::Relaxed);
    state.bridge.tts.stop();
    state.bridge.supervisor.write_admin_handoff_marker();
    relaunch_self_as_admin()?;
    app.exit(0);
    Ok(())
}

#[tauri::command]
async fn probe_realtime_endpoint(
    provider: String,
    ws_url: Option<String>,
    api_key: String,
    model: String,
) -> Result<Value, String> {
    let kind = realtime_voice::RealtimeProviderKind::from_label(&provider)
        .ok_or_else(|| format!("Unsupported realtime provider: {provider}"))?;
    let cfg = realtime_voice::RealtimeSessionConfig {
        provider: kind,
        ws_url: ws_url.unwrap_or_default(),
        api_key,
        model,
        system_prompt: "鱼control realtime handshake probe".into(),
        silence_duration_ms: 270,
    };
    realtime_voice::probe_realtime_handshake(&cfg).await?;
    Ok(json!({
        "ok": true,
        "provider": kind.as_label(),
    }))
}

#[tauri::command]
async fn quit_island(app: AppHandle, state: tauri::State<'_, AppContext>) -> Result<(), String> {
    state.bridge.stop_workers.store(true, Ordering::Relaxed);
    state.bridge.tts.stop();
    let _ = restore_system_cursors_watchdog();
    let sid = state.bridge.current_snapshot().session_id;
    state
        .bridge
        .supervisor
        .shutdown_if_owned(&state.bridge.http, Some(&sid))
        .await;
    app.exit(0);
    Ok(())
}

fn install_panic_logger() {
    std::panic::set_hook(Box::new(|info| {
        let _ = restore_system_cursors_watchdog();
        let base = env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".into());
        let dir = std::path::PathBuf::from(base).join("MiniSkydive");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("yu-island-crash.log");
        let thread_name = std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let msg = format!("[{ts}] PANIC in thread '{thread_name}': {info}\n");
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            use std::io::Write as _;
            let _ = f.write_all(msg.as_bytes());
        }
        eprintln!("{msg}");
    }));
}

fn main() {
    install_panic_logger();
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--mcp") {
        mcp_server::run_mcp_stdio_server();
        return;
    }
    if args.iter().any(|a| a == "--bench") {
        let out_path = args
            .windows(2)
            .find(|w| w[0] == "--bench-out")
            .map(|w| std::path::PathBuf::from(&w[1]));
        bench::run_cli_benchmark(out_path.as_deref());
        return;
    }
    if let Some(ev_path) = args
        .windows(2)
        .find(|w| w[0] == "--replay-clicks")
        .map(|w| std::path::PathBuf::from(&w[1]))
    {
        let out_path = args
            .windows(2)
            .find(|w| w[0] == "--out")
            .map(|w| std::path::PathBuf::from(&w[1]));
        bench::run_click_replay_eval(&ev_path, out_path.as_deref());
        return;
    }
    let dry_run = args.iter().any(|a| a == "--dry-run")
        || matches!(
            env::var("SKYDIVE_DRY_RUN")
                .unwrap_or_default()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        );
    let adopt_requested = args.iter().any(|a| a == "--adopt-backend");
    let _single_instance_guard = if adopt_requested {
        None
    } else {
        match acquire_single_instance() {
            Some(guard) => Some(guard),
            None => return,
        }
    };
    let port: u16 = env::var("PORT_BRAIN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8790);

    let _ = win_input::safe_initialize_input_state();
    let supervisor = Arc::new(BrainSupervisor::new(port, adopt_requested));
    let (screen_w, screen_h) = primary_screen_physical_size();
    let bridge = Arc::new(SessionBridge::new(
        supervisor.clone(),
        is_elevated_admin(),
        screen_w,
        screen_h,
    ));
    let hit_box = Arc::new(IslandHitBox::new());
    let init_stealth = bridge.current_snapshot().capture_stealth;
    hit_box.capture_stealth.store(init_stealth, Ordering::Relaxed);

    tauri::Builder::default()
        .setup({
            let bridge = bridge.clone();
            let hit_box = hit_box.clone();
            move |app| {
                let (vx, vy, vw, vh) = virtual_screen_physical_bounds();
                let overlay_win = WebviewWindowBuilder::new(
                    app,
                    "overlay",
                    WebviewUrl::App("overlay.html".into()),
                )
                .title("yu-control-overlay")
                .decorations(false)
                .transparent(true)
                .shadow(false)
                .always_on_top(true)
                .skip_taskbar(true)
                .resizable(false)
                .focused(false)
                .build()?;
                let _ = overlay_win.set_size(Size::Physical(PhysicalSize::new(vw as u32, (vh + 2) as u32)));
                let _ = overlay_win.set_position(Position::Physical(PhysicalPosition::new(vx, vy - 2)));

                let island_win = WebviewWindowBuilder::new(
                    app,
                    "island",
                    WebviewUrl::App("index.html".into()),
                )
                .title("yu-control")
                .decorations(false)
                .transparent(true)
                .shadow(false)
                .always_on_top(true)
                .skip_taskbar(true)
                .resizable(false)
                .focused(false)
                .build()?;

                let island_hwnd = island_win.hwnd()?.0 as isize;
                let overlay_hwnd = overlay_win.hwnd()?.0 as isize;

                let scale = window_dpi_scale(island_hwnd);
                let phys_w = ((ISLAND_STAGE_WIDTH as f64) * scale).round() as i32;
                let phys_h = ((ISLAND_STAGE_HEIGHT as f64) * scale).round() as i32;
                let pos_x = ((screen_w - phys_w) / 2).max(0);
                let _ = island_win.set_size(Size::Physical(PhysicalSize::new(phys_w as u32, phys_h as u32)));
                let _ = island_win.set_position(Position::Physical(PhysicalPosition::new(pos_x, -2)));

                configure_floating_window(overlay_hwnd, true, init_stealth);
                configure_floating_window(island_hwnd, false, init_stealth);

                setup_system_tray(app.handle(), island_hwnd, bridge.clone())?;

                let bridge_esc = bridge.clone();
                let app_esc = app.handle().clone();
                let on_esc = Arc::new(move || {
                    let _ = bridge_esc.stop_active();
                    let _ = app_esc.emit_to("island", "island://confirm-clear", json!({}));
                    let _ = app_esc.emit_to("island", "island://state", bridge_esc.current_snapshot());
                });
                let bridge_take = bridge.clone();
                let app_take = app.handle().clone();
                let on_takeover = Arc::new(move |touch: &'static str| {
                    let _ = bridge_take.stop_active();
                    let _ = app_take.emit_to("island", "island://confirm-clear", json!({}));
                    let _ = app_take.emit_to(
                        "island",
                        "island://bubble",
                        json!({
                            "text": format!("检测到你的{touch}接管，鱼鱼已暂停操作。"),
                            "kind": "info"
                        }),
                    );
                    let _ = app_take.emit_to("island", "island://state", bridge_take.current_snapshot());
                });
                spawn_hit_test_and_hotkey_workers(
                    app.handle().clone(),
                    island_hwnd,
                    hit_box.clone(),
                    bridge.task_busy_atomic.clone(),
                    on_esc,
                    on_takeover,
                );
                spawn_session_worker(app.handle().clone(), bridge.clone(), dry_run);

                app.manage(AppContext {
                    bridge,
                    hit_box,
                    island_hwnd,
                    overlay_hwnd,
                });
                Ok(())
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_island_snapshot,
            update_capsule_bounds,
            send_user_text,
            toggle_live_mic,
            set_tts_voice,
            set_interaction_mode,
            set_high_risk_confirm,
            resolve_high_risk_confirm,
            set_hud_visible,
            stop_active_task,
            clear_screen_ink,
            set_capture_stealth,
            fetch_brain_config,
            save_brain_config,
            probe_llm_endpoint,
            probe_realtime_endpoint,
            unload_aispeech_vram,
            restart_as_admin,
            quit_island,
        ])
        .run(tauri::generate_context!())
        .expect("error while running yu-control Dynamic Island");
}

fn setup_system_tray(
    app: &AppHandle,
    island_hwnd: isize,
    bridge: Arc<SessionBridge>,
) -> tauri::Result<()> {
    let toggle_item =
        MenuItem::with_id(app, "toggle", "展开 / 收起灵动岛 (Alt+Space)", true, None::<&str>)?;
    let stop_item =
        MenuItem::with_id(app, "stop", "停止当前任务 (双击 Esc)", true, None::<&str>)?;
    let clear_item = MenuItem::with_id(app, "clear", "清除屏幕画笔标注", true, None::<&str>)?;
    let quit_item = MenuItem::with_id(app, "quit", "退出 鱼control", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&toggle_item, &stop_item, &clear_item, &quit_item])?;

    let mut builder = TrayIconBuilder::new()
        .tooltip("鱼control · Dynamic Island")
        .menu(&menu)
        .on_menu_event(move |app_handle, event| match event.id().as_ref() {
            "toggle" => {
                focus_island_window(island_hwnd);
                let _ = app_handle.emit_to("island", "island://toggle-command", json!({}));
            }
            "stop" => {
                let _ = bridge.stop_active();
                let _ = app_handle.emit_to("island", "island://state", bridge.current_snapshot());
            }
            "clear" => {
                let _ = app_handle.emit_to(
                    "overlay",
                    "overlay://ink",
                    json!({ "shape": "clear", "params": {} }),
                );
            }
            "quit" => {
                bridge.stop_workers.store(true, Ordering::Relaxed);
                bridge.tts.stop();
                let _ = restore_system_cursors_watchdog();
                let b = bridge.clone();
                let ah = app_handle.clone();
                tauri::async_runtime::spawn(async move {
                    let sid = b.current_snapshot().session_id;
                    b.supervisor.shutdown_if_owned(&b.http, Some(&sid)).await;
                    ah.exit(0);
                });
            }
            _ => {}
        });

    if let Some(icon) = load_crisp_tray_icon(app) {
        builder = builder.icon(icon);
    }
    let _ = builder.build(app)?;
    Ok(())
}

/// Decode the dedicated 32x32 tight-cropped tray PNG for sharp Windows taskbar tray rendering,
/// falling back cleanly to Tauri's default window icon if decoding ever fails.
fn load_crisp_tray_icon(app: &AppHandle) -> Option<tauri::image::Image<'static>> {
    const TRAY_PNG: &[u8] = include_bytes!("../icons/tray.png");
    if let Ok(dyn_img) = image::load_from_memory(TRAY_PNG) {
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        if w > 0 && h > 0 {
            return Some(tauri::image::Image::new_owned(rgba.into_raw(), w, h));
        }
    }
    app.default_window_icon().cloned().map(|img| img.to_owned())
}
