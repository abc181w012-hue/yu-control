use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tauri::{AppHandle, Emitter};

use crate::action_parser::{parse_action_line, resolve_anchor_command, AnchorRegistry, ParsedAction};
use crate::cad_draw_engine::{
    draw_svg_on_screen_rect, extract_cad_blueprint_from_text, extract_svg_from_text,
    save_svg_artifact, write_blueprint_to_dxf,
};
use crate::dxgi_capture::{capture_screen_with_fallback, DxgiScreenCapturer};
use crate::llm_client::{
    direct_specialist_completion, discover_local_specialist_config, stream_vision_actions,
    DirectLlmConfig, SpecialistKind,
};
use crate::macro_engine::{default_macros_path, record_macro_success};
use crate::ort_engine::{RustDinov2Verifier, RustLatentPredictor};
use crate::session_bridge::{assess_command_risk, SessionBridge};
use crate::win32_island::foreground_window_title;
use crate::win_input::execute_wire_command;
use crate::win_uia::{capture_foreground_uia_anchors, format_uia_context};
use crate::winrt_ocr::{extract_som_markers_from_jpeg, format_som_context};

const STANDALONE_SYSTEM_PROMPT: &str = "\
你是 鱼control 纯 Rust 原生桌面智能体。根据当前桌面截图、UIA 控件句柄 (@u1..) 与 WinRT OCR 锚点 (@t1..)，逐行输出极简动作指令：
可用指令（每行一条，不要输出解释文本）：
- click @u1 / click @t2 / click X Y
- double_click @u1 / double_click X Y
- right_click @u1 / right_click X Y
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

const CAD_SPECIALIST_PROMPT: &str = "\
你是专业 CAD 参数化制图引擎。请严格输出一个纯 JSON 对象（不要任何解释文字），单位默认毫米 (mm)：
{
  \"title\": \"简短英文图纸名\",
  \"units\": \"mm\",
  \"layers\": [{\"name\": \"OUTLINE\", \"color\": 7}, {\"name\": \"DIM\", \"color\": 3}, {\"name\": \"CENTER\", \"color\": 1}],
  \"entities\": [
    {\"type\": \"rect\", \"x\": 0, \"y\": 0, \"w\": 100, \"h\": 60, \"layer\": \"OUTLINE\"},
    {\"type\": \"circle\", \"cx\": 50, \"cy\": 30, \"r\": 15, \"layer\": \"OUTLINE\"},
    {\"type\": \"line\", \"x1\": 0, \"y1\": 30, \"x2\": 100, \"y2\": 30, \"layer\": \"CENTER\"},
    {\"type\": \"arc\", \"cx\": 50, \"cy\": 30, \"r\": 22, \"start_deg\": 0, \"end_deg\": 180, \"layer\": \"OUTLINE\"},
    {\"type\": \"polyline\", \"points\": [[0,0],[40,0],[40,20]], \"closed\": false, \"layer\": \"OUTLINE\"},
    {\"type\": \"text\", \"x\": 5, \"y\": 68, \"text\": \"100x60mm\", \"height\": 6, \"layer\": \"DIM\"}
  ]
}
要求：几何尺寸精确、闭合严密、合理分层、包含必要孔位/中心线/文字标注。";

const SVG_SPECIALIST_PROMPT: &str = "\
你是专业矢量线稿绘画引擎（类似 OmniSVG / StarVector）。请严格输出一个完整 <svg viewBox=\"0 0 512 512\">...</svg> 代码块（不要任何解释文字）。
要求：
1. 使用干净流畅的 <path d=\"M... C... Q... Z\"/>、<circle>、<ellipse>、<rect>、<line>、<polygon> 描绘主体结构与细节；
2. 线条层次丰富、构图饱满居中、尽量使用贝塞尔曲线 C/Q 替代折线，适合机械绘笔一笔一划描出。";

fn detect_specialist_intent(goal: &str, fg_title: &str) -> Option<SpecialistKind> {
    let g = goal.to_ascii_lowercase();
    let fg = fg_title.to_ascii_lowercase();
    let cad_words = [
        "cad", "dxf", "dwg", "平面图", "户型", "机械图", "零件", "法兰", "支架", "立面图", "图纸", "工程图",
    ];
    if cad_words.iter().any(|w| g.contains(w))
        || (fg.contains("autocad") && (g.contains("画") || g.contains("绘") || g.contains("生成")))
    {
        return Some(SpecialistKind::Cad);
    }
    let draw_words = [
        "画一", "画个", "画幅", "画只", "绘制", "简笔画", "素描", "插画", "线稿", "svg", "画画",
    ];
    if draw_words.iter().any(|w| g.contains(w)) {
        return Some(SpecialistKind::Svg);
    }
    None
}

fn is_drawing_canvas_window(fg_title: &str) -> bool {
    let low = fg_title.to_ascii_lowercase();
    [
        "画图", "paint", "photoshop", "krita", "sai", "clip studio", "figma", "excalidraw",
        "freeform", "whiteboard", "白板", "board",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

pub async fn run_standalone_rust_goal(
    app: AppHandle,
    bridge: Arc<SessionBridge>,
    cfg: DirectLlmConfig,
    goal: String,
) -> Result<(), String> {
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| format!("Standalone HTTP client error: {e}"))?;

    // 专业快路径：CAD 参数化 DXF 引擎 / SVG 贝塞尔绘笔引擎（优先自动路由本地 LM Studio 专用模型）
    let fg_title_init = foreground_window_title();
    if let Some(kind) = detect_specialist_intent(&goal, &fg_title_init) {
        {
            let mut snap = bridge.snapshot.lock().unwrap();
            snap.phase = "working".into();
            snap.status_label = if kind == SpecialistKind::Cad {
                "CAD_ENGINE".into()
            } else {
                "SVG_BRUSH".into()
            };
            snap.active_task = goal.clone();
        }
        let _ = app.emit_to("island", "island://state", bridge.current_snapshot());

        let routed_cfg = discover_local_specialist_config(&http, kind)
            .await
            .unwrap_or_else(|| cfg.clone());
        let route_tag = routed_cfg.model.clone();

        let outcome = match kind {
            SpecialistKind::Cad => {
                let raw = direct_specialist_completion(
                    &http,
                    &routed_cfg,
                    CAD_SPECIALIST_PROMPT,
                    &format!("请为以下需求生成精确 CAD 毫米级 JSON 蓝图：{goal}"),
                )
                .await?;
                let bp = extract_cad_blueprint_from_text(&raw)?;
                let rep = write_blueprint_to_dxf(&bp, None)?;
                let msg = format!(
                    "CAD 精确制图完成 [{route_tag}]：已生成 {} 个图元（{} 层，尺寸 {:.0}x{:.0}mm）-> {}",
                    rep.entity_count,
                    rep.layer_count,
                    (rep.bbox_max[0] - rep.bbox_min[0]).abs(),
                    (rep.bbox_max[1] - rep.bbox_min[1]).abs(),
                    rep.dxf_path
                );
                let path_open = rep.dxf_path.clone();
                let _ = std::process::Command::new("cmd")
                    .args(["/C", "start", "", &path_open])
                    .spawn();
                msg
            }
            SpecialistKind::Svg => {
                let raw = direct_specialist_completion(
                    &http,
                    &routed_cfg,
                    SVG_SPECIALIST_PROMPT,
                    &format!("请为以下绘画主题生成高精度 SVG 矢量线稿：{goal}"),
                )
                .await?;
                let svg = extract_svg_from_text(&raw)
                    .ok_or_else(|| "模型未返回有效 <svg>...</svg> 代码".to_string())?;
                let svg_path = save_svg_artifact(&svg, &goal)?;
                let snap = bridge.current_snapshot();
                if snap.interaction_mode == "drive" && is_drawing_canvas_window(&fg_title_init) {
                    let (sw, sh) = crate::win32_island::primary_screen_physical_size();
                    let cw = (sw as f64 * 0.45) as i32;
                    let ch = (sh as f64 * 0.48) as i32;
                    let cx = (sw - cw) / 2;
                    let cy = (sh - ch) / 2;
                    let svg_draw = svg.clone();
                    let (strokes, pts) = tokio::task::spawn_blocking(move || {
                        draw_svg_on_screen_rect(&svg_draw, cx, cy, cw, ch, false)
                    })
                    .await
                    .map_err(|e| format!("SVG draw join error: {e}"))??;
                    format!(
                        "贝塞尔绘笔绘制完成 [{route_tag}]：{strokes} 条平滑路径 / {pts} 采样点，SVG 已保存 -> {svg_path}"
                    )
                } else {
                    let _ = std::process::Command::new("cmd")
                        .args(["/C", "start", "", &svg_path])
                        .spawn();
                    format!(
                        "高精度 SVG 矢量图已生成 [{route_tag}] -> {svg_path}（切到画图/PS 并在接管模式下会自动用贝塞尔绘笔实绘）"
                    )
                }
            }
        };

        bridge.tts.speak(&outcome);
        let _ = app.emit_to(
            "island",
            "island://bubble",
            json!({ "text": outcome, "kind": "reply" }),
        );
        {
            let mut snap = bridge.snapshot.lock().unwrap();
            snap.active_task.clear();
            snap.phase = if snap.live_mic { "idle".into() } else { "paused".into() };
        }
        let _ = app.emit_to("island", "island://state", bridge.current_snapshot());
        return Ok(());
    }

    let mut verifier = RustDinov2Verifier::new(None, 60, 0.06);
    let mut predictor = RustLatentPredictor::new(None, 0.45);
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
        let (uia_text, ocr_text, anchors) = tokio::task::spawn_blocking(move || {
            let uia = capture_foreground_uia_anchors(mapping, 28, 120);
            let ocr = extract_som_markers_from_jpeg(&pre_jpg, 42);
            let mut reg_map: HashMap<String, (i32, i32)> = HashMap::new();
            for (idx, a) in uia.iter().enumerate() {
                reg_map.insert(format!("@u{}", idx + 1), (a.cx, a.cy));
            }
            for (idx, m) in ocr.iter().enumerate() {
                reg_map.insert(format!("@t{}", idx + 1), (m.cx, m.cy));
            }
            (
                format_uia_context(&uia),
                format_som_context(&ocr),
                AnchorRegistry::from_map(reg_map),
            )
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
        let mut last_wire_cmd = String::new();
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
                ParsedAction::Wire(raw_line) => {
                    let line = resolve_anchor_command(&raw_line, &anchors);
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
                            last_wire_cmd = line.clone();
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
                    let mut note = format!(
                        "DINOv2 语义变化={:.3} ({})",
                        delta.effective_distance,
                        if delta.meaningful_change { "界面已更新" } else { "界面无明显变化" }
                    );
                    if !last_wire_cmd.is_empty() && predictor.is_model_present() {
                        if let (Ok(e_pre), Ok(e_post)) = (
                            verifier.encode_jpeg(&frame.jpeg_bytes),
                            verifier.encode_jpeg(&post_fr.jpeg_bytes),
                        ) {
                            if let Ok(surp) = predictor.compute_surprise(&e_pre.cls, &last_wire_cmd, &e_post.cls) {
                                note.push_str(&format!(
                                    "；JEPA 惊奇度={:.3}{}",
                                    surp.surprise,
                                    if surp.anomalous { " (异常跳变，请复查弹窗/落点)" } else { "" }
                                ));
                            }
                        }
                    }
                    step_notes.push(note);
                }
            }
        }
    }

    verifier.unload();
    predictor.unload();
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

/// Zero-token visual sentinel for `watch` mode: monitors foreground title and WinRT OCR keywords.
pub async fn run_watch_sentinel(
    app: AppHandle,
    bridge: Arc<SessionBridge>,
    raw_query: String,
) {
    let cleaned = raw_query
        .trim()
        .trim_start_matches("盯屏:")
        .trim_start_matches("盯屏：")
        .trim_start_matches("watch:")
        .trim();
    let keywords: Vec<String> = cleaned
        .split([',', '，', '、', ';', '；', '|'])
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if keywords.is_empty() {
        return;
    }

    {
        let mut snap = bridge.snapshot.lock().unwrap();
        snap.phase = "working".into();
        snap.status_label = "WATCH_SENTINEL".into();
        snap.active_task = format!("盯屏哨兵：{}", keywords.join(" / "));
    }
    let _ = app.emit_to("island", "island://state", bridge.current_snapshot());
    let _ = app.emit_to(
        "island",
        "island://bubble",
        json!({
            "text": format!("零成本盯屏哨兵已启动，监控关键词：{}（切换模式或双击 Esc 退出）", keywords.join(" / ")),
            "kind": "reply"
        }),
    );

    // Poll up to 10 minutes (300 ticks * 2s), 0 API tokens, 0 VRAM
    for _ in 0..300 {
        let cur = bridge.current_snapshot();
        if cur.interaction_mode != "watch" || cur.active_task.is_empty() {
            break;
        }
        let kws = keywords.clone();
        let hit = tokio::task::spawn_blocking(move || {
            let mut slot: Option<DxgiScreenCapturer> = None;
            let frame = capture_screen_with_fallback(&mut slot, "primary", 0, 1280, 62).ok()?;
            let fg = foreground_window_title();
            let fg_low = fg.to_ascii_lowercase();
            for kw in &kws {
                if fg_low.contains(kw) {
                    return Some((kw.clone(), format!("窗口标题命中：{fg}")));
                }
            }
            let ocr = extract_som_markers_from_jpeg(&frame.jpeg_bytes, 60);
            for kw in &kws {
                if let Some(m) = ocr.iter().find(|m| m.text.to_ascii_lowercase().contains(kw)) {
                    return Some((kw.clone(), format!("屏幕文字命中：{}", m.text)));
                }
            }
            None
        })
        .await
        .ok()
        .flatten();

        if let Some((kw, detail)) = hit {
            let msg = format!("盯屏触发 [{kw}]：{detail}");
            bridge.tts.speak(&msg);
            let _ = app.emit_to("island", "island://bubble", json!({ "text": msg, "kind": "reply" }));
            break;
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }

    {
        let mut snap = bridge.snapshot.lock().unwrap();
        snap.active_task.clear();
        snap.phase = if snap.live_mic { "idle".into() } else { "paused".into() };
    }
    let _ = app.emit_to("island", "island://state", bridge.current_snapshot());
}
