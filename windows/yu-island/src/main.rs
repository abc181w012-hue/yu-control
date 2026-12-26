#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio_io;
mod brain_supervisor;
mod dpapi_store;
mod dxgi_capture;
mod session_bridge;
mod win32_island;
mod win_input;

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
use dpapi_store::save_local_settings;
use session_bridge::{spawn_session_worker, IslandSnapshot, SessionBridge};
use win32_island::{
    configure_floating_window, focus_island_window, is_elevated_admin,
    primary_screen_physical_size, relaunch_self_as_admin, set_window_capture_stealth,
    spawn_hit_test_and_hotkey_workers, virtual_screen_physical_bounds, window_dpi_scale,
    IslandHitBox, ISLAND_STAGE_HEIGHT, ISLAND_STAGE_WIDTH,
};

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
fn send_user_text(
    text: String,
    app: AppHandle,
    state: tauri::State<'_, AppContext>,
) -> Result<(), String> {
    state.bridge.submit_text(&text)?;
    let _ = app.emit_to("island", "island://state", state.bridge.current_snapshot());
    Ok(())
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
        let mut snap = state.bridge.snapshot.lock().unwrap();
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
            state.bridge.capture_cfg.lock().unwrap().mode = m.to_string();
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
async fn quit_island(app: AppHandle, state: tauri::State<'_, AppContext>) -> Result<(), String> {
    state.bridge.stop_workers.store(true, Ordering::Relaxed);
    state.bridge.tts.stop();
    let sid = state.bridge.current_snapshot().session_id;
    state
        .bridge
        .supervisor
        .shutdown_if_owned(&state.bridge.http, Some(&sid))
        .await;
    app.exit(0);
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let dry_run = args.iter().any(|a| a == "--dry-run")
        || matches!(
            env::var("SKYDIVE_DRY_RUN")
                .unwrap_or_default()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        );
    let adopt_requested = args.iter().any(|a| a == "--adopt-backend");
    let port: u16 = env::var("PORT_BRAIN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8790);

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
                let _ = overlay_win.set_size(Size::Physical(PhysicalSize::new(vw as u32, vh as u32)));
                let _ = overlay_win.set_position(Position::Physical(PhysicalPosition::new(vx, vy)));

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
                let _ = island_win.set_position(Position::Physical(PhysicalPosition::new(pos_x, 0)));

                configure_floating_window(overlay_hwnd, true, init_stealth);
                configure_floating_window(island_hwnd, false, init_stealth);

                setup_system_tray(app.handle(), island_hwnd, bridge.clone())?;

                let bridge_esc = bridge.clone();
                let app_esc = app.handle().clone();
                let on_esc = Arc::new(move || {
                    let _ = bridge_esc.stop_active();
                    let _ = app_esc.emit_to("island", "island://state", bridge_esc.current_snapshot());
                });
                spawn_hit_test_and_hotkey_workers(
                    app.handle().clone(),
                    island_hwnd,
                    hit_box.clone(),
                    on_esc,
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
            stop_active_task,
            clear_screen_ink,
            set_capture_stealth,
            fetch_brain_config,
            save_brain_config,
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

    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }
    let _ = builder.build(app)?;
    Ok(())
}
