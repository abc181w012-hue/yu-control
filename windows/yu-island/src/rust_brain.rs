use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tauri::{AppHandle, Emitter};

use crate::action_parser::{parse_action_line, ParsedAction};
use crate::dxgi_capture::{capture_screen_with_fallback, DxgiScreenCapturer};
use crate::llm_client::{stream_vision_actions, DirectLlmConfig};
use crate::macro_engine::{default_macros_path, record_macro_success};
use crate::ort_engine::RustDinov2Verifier;
use crate::session_bridge::{assess_command_risk, SessionBridge};
use crate::win32_island::foreground_window_title;
use crate::win_input::execute_wire_command;
use crate::win_uia::{capture_foreground_uia_anchors, format_uia_context};
use crate::winrt_ocr::{extract_som_markers_from_jpeg, format_som_context};

const STANDALONE_SYSTEM_PROMPT: &str = "\
你是 鱼control 纯 Rust 原生桌面智能体。根据当前桌面截图、UIA 控件坐标与 WinRT OCR 坐标锚点，逐行输出极简动作指令：
可用指令（每行一条，不要输出解释文本）：
- click X Y
- double_click X Y
- right_click X Y
- type \"文本\"
- press enter / tab / esc / backspace
- hotkey ctrl+c / ctrl+v / ctrl+s
- scroll 0 -300
- open_app \"应用名\"
- open_url \"https://...\"
- wait 500
- say \"简短中文回复\"
- done \"完成说明\"
若只需回答问题或任务已完成，输出 say 与 done 结束。";

pub async fn run_standalone_rust_goal(
    app: AppHandle,
    bridge: Arc<SessionBridge>,
    cfg: DirectLlmConfig,
    goal: String,
) -> Result<(), String> {
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(45))
        .build()
        .map_err(|e| format!("Standalone HTTP client error: {e}"))?;

    let mut verifier = RustDinov2Verifier::new(None, 60, 0.06);
    let mut executed_wires: Vec<String> = Vec::new();
    let mut step_notes: Vec<String> = Vec::new();
    let max_steps: usize = 6;

    {
        let mut snap = bridge.snapshot.lock().unwrap();
        snap.phase = "working".into();
        snap.status_label = "RUST_AGENT".into();
        snap.active_task = goal.clone();
    }
    let _ = app.emit_to("island", "island://state", bridge.current_snapshot());

    for step in 1..=max_steps {
        let (cap_mode, cap_disp, cap_edge, cap_qual) = {
            let c = bridge.capture_cfg.lock().unwrap();
            (c.mode.clone(), c.display, c.max_edge, c.jpeg_quality)
        };

        let frame = tokio::task::spawn_blocking(move || {
            let mut slot: Option<DxgiScreenCapturer> = None;
            capture_screen_with_fallback(&mut slot, &cap_mode, cap_disp, cap_edge, cap_qual)
        })
        .await
        .map_err(|e| format!("Capture join error: {e}"))??;

        let mapping = frame.mapping;
        let pre_jpg = frame.jpeg_bytes.clone();
        let (uia_text, ocr_text) = tokio::task::spawn_blocking(move || {
            let uia = capture_foreground_uia_anchors(mapping, 28, 120);
            let ocr = extract_som_markers_from_jpeg(&pre_jpg, 42);
            (format_uia_context(&uia), format_som_context(&ocr))
        })
        .await
        .unwrap_or_default();

        let snap = bridge.current_snapshot();
        let mode_hint = if snap.interaction_mode == "drive" {
            "当前模式：接管（允许键鼠操作）"
        } else {
            "当前模式：仅指引（禁止键鼠操作，仅用 say 回复）"
        };

        let mut user_prompt = format!(
            "任务目标：{goal}\n步骤：{step}/{max_steps}\n{mode_hint}\n截图分辨率：{}x{}\n",
            mapping.frame_w, mapping.frame_h
        );
        if !uia_text.is_empty() {
            user_prompt.push_str(&uia_text);
        }
        if !ocr_text.is_empty() {
            user_prompt.push_str(&ocr_text);
        }
        if !step_notes.is_empty() {
            user_prompt.push_str("已执行步骤反馈：\n");
            for n in &step_notes {
                user_prompt.push_str(&format!("- {n}\n"));
            }
        }

        let mut parsed_actions: Vec<ParsedAction> = Vec::new();
        let raw_reply = stream_vision_actions(
            &http,
            &cfg,
            STANDALONE_SYSTEM_PROMPT,
            &user_prompt,
            &frame.jpeg_bytes,
            |line| {
                if let Some(act) = parse_action_line(&line) {
                    parsed_actions.push(act);
                }
            },
        )
        .await?;

        if parsed_actions.is_empty() {
            let clean = raw_reply.trim();
            if !clean.is_empty() {
                let _ = app.emit_to(
                    "island",
                    "island://bubble",
                    json!({ "text": clean, "kind": "reply" }),
                );
            }
            break;
        }

        let mut finished = false;
        let mut ran_wire_in_step = false;
        for act in parsed_actions {
            match act {
                ParsedAction::Say(text) => {
                    bridge.tts.speak(&text);
                    let _ = app.emit_to(
                        "island",
                        "island://bubble",
                        json!({ "text": text, "kind": "reply" }),
                    );
                }
                ParsedAction::Done(msg) => {
                    if !msg.is_empty() {
                        let _ = app.emit_to(
                            "island",
                            "island://bubble",
                            json!({ "text": msg, "kind": "reply" }),
                        );
                    }
                    finished = true;
                }
                ParsedAction::Noop => {
                    finished = true;
                }
                ParsedAction::Wait(ms) => {
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                }
                ParsedAction::Wire(line) => {
                    let cur_snap = bridge.current_snapshot();
                    let is_dry = cur_snap.interaction_mode != "drive";
                    if !is_dry && cur_snap.confirm_high_risk {
                        let fg = foreground_window_title();
                        if let Some((title, _)) = assess_command_risk(&line, &fg) {
                            let warn = format!("纯 Rust 安全闸门拦截高危操作（{title}）：{line}");
                            let _ = app.emit_to(
                                "island",
                                "island://bubble",
                                json!({ "text": warn, "kind": "error" }),
                            );
                            finished = true;
                            break;
                        }
                    }
                    let line_exec = line.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        execute_wire_command(&line_exec, Some(mapping), is_dry)
                    })
                    .await
                    .unwrap_or_else(|e| Err(format!("exec join error: {e}")));

                    match res {
                        Ok(()) => {
                            if !is_dry {
                                executed_wires.push(line.clone());
                            }
                            ran_wire_in_step = true;
                            step_notes.push(format!("已执行 `{line}`"));
                        }
                        Err(err) => {
                            step_notes.push(format!("执行 `{line}` 失败：{err}"));
                        }
                    }
                }
            }
        }

        if finished {
            if !executed_wires.is_empty() {
                record_macro_success(&default_macros_path(), &goal, &executed_wires);
            }
            break;
        }

        // 动作后使用 Rust ort DINOv2-small 计算潜空间变化，给下一步提供语义反馈
        if ran_wire_in_step && verifier.is_model_present() {
            tokio::time::sleep(Duration::from_millis(260)).await;
            let (cap_mode, cap_disp, cap_edge, cap_qual) = {
                let c = bridge.capture_cfg.lock().unwrap();
                (c.mode.clone(), c.display, c.max_edge, c.jpeg_quality)
            };
            if let Ok(Ok(post_fr)) = tokio::task::spawn_blocking(move || {
                let mut slot: Option<DxgiScreenCapturer> = None;
                capture_screen_with_fallback(&mut slot, &cap_mode, cap_disp, cap_edge, cap_qual)
            })
            .await
            {
                if let Ok(delta) = verifier.compare_frames(&frame.jpeg_bytes, &post_fr.jpeg_bytes, None) {
                    step_notes.push(format!(
                        "DINOv2 语义变化={:.3} ({})",
                        delta.effective_distance,
                        if delta.meaningful_change { "界面已更新" } else { "界面无明显变化" }
                    ));
                }
            }
        }
    }

    verifier.unload();
    {
        let mut snap = bridge.snapshot.lock().unwrap();
        snap.active_task.clear();
        snap.phase = if snap.connected {
            if snap.live_mic { "idle".into() } else { "paused".into() }
        } else {
            "offline".into()
        };
    }
    let _ = app.emit_to("island", "island://state", bridge.current_snapshot());
    Ok(())
}
