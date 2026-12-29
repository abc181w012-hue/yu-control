use std::collections::HashMap;
use std::io::{self, BufRead, Write};

use base64::Engine as _;
use serde_json::{json, Value};

use crate::action_parser::{fuse_uia_and_ocr_anchors, resolve_anchor_command, AnchorRegistry};
use crate::cad_draw_engine::{
    draw_svg_on_screen_rect, save_svg_artifact, write_blueprint_to_dxf, CadBlueprint,
};
use crate::dxgi_capture::{capture_screen_with_fallback, DxgiScreenCapturer};
use crate::image_vectorizer::vectorize_image_file;
use crate::macro_engine::{default_macros_path, match_local_macro};
use crate::memory_store::{append_memory_entry, default_memory_path, search_memory};
use crate::office_engine::generate_office_artifact;
use crate::ort_engine::{RustDinov2Verifier, RustLatentPredictor};
use crate::rust_brain::global_revision_controller;
use crate::session_bridge::assess_command_risk;
use crate::win32_island::foreground_window_title;
use crate::win_input::{
    current_input_state, execute_wire_command, global_sync_input_mutex,
    release_all_inputs_and_verify, safe_initialize_input_state, FrameMapping, InputState,
};
use crate::win_uia::{capture_foreground_uia_anchors_cached, invalidate_uia_cache};
use crate::winrt_ocr::extract_som_markers_from_jpeg;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Unified Rust Safety Gate entry for all MCP desktop actions:
/// holds single sync input mutex, verifies non-Unknown InputState + revision, executes, and verifies release.
fn execute_mcp_desktop_action(
    cmd: &str,
    mapping: Option<FrameMapping>,
    dry_run: bool,
) -> Result<(), String> {
    if dry_run {
        return execute_wire_command(cmd, mapping, true);
    }
    let _lease = global_sync_input_mutex().lock().unwrap_or_else(|e| e.into_inner());
    let rev = global_revision_controller().current_revision();
    if !global_revision_controller().is_revision_current(rev) {
        return Err(format!("RevisionStale: MCP action cancelled before dispatch rev={rev}"));
    }
    if current_input_state() == InputState::Unknown {
        return Err(
            "UnknownInputState: MCP desktop input blocked until safe_initialize_input_state verifies Clean".into(),
        );
    }
    let res = execute_wire_command(cmd, mapping, false);
    let _ = release_all_inputs_and_verify();
    res
}

/// Append each MPC pre-action alert & post-action actual change to `~/.yu-control/telemetry/mpc_alerts.jsonl`
/// and return cumulative false-positive rate stats (alerted likely_noop, yet screen actually changed).
fn record_mpc_alert_telemetry(
    resolved_cmd: &str,
    expected_delta: Option<f32>,
    alerted_noop: bool,
    actual_effective_distance: f32,
    actual_changed: bool,
) -> Value {
    let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
    let dir = std::path::PathBuf::from(home).join(".yu-control").join("telemetry");
    let _ = std::fs::create_dir_all(&dir);
    let log_path = dir.join("mpc_alerts.jsonl");
    let is_fp = alerted_noop && actual_changed;
    let ts_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let rec = json!({
        "ts_ms": ts_ms,
        "command": resolved_cmd,
        "expected_delta": expected_delta,
        "alerted_noop": alerted_noop,
        "actual_effective_distance": actual_effective_distance,
        "actual_changed": actual_changed,
        "false_positive": is_fp
    });
    if let Ok(mut fh) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    {
        let _ = writeln!(fh, "{rec}");
    }

    let mut total_events = 0u64;
    let mut total_alerts = 0u64;
    let mut false_positives = 0u64;
    if let Ok(content) = std::fs::read_to_string(&log_path) {
        for line in content.lines() {
            if let Ok(v) = serde_json::from_str::<Value>(line) {
                total_events += 1;
                if v.get("alerted_noop").and_then(Value::as_bool).unwrap_or(false) {
                    total_alerts += 1;
                    if v.get("false_positive").and_then(Value::as_bool).unwrap_or(false) {
                        false_positives += 1;
                    }
                }
            }
        }
    }
    let fpr = if total_alerts > 0 {
        ((false_positives as f64 / total_alerts as f64) * 10000.0).round() / 10000.0
    } else {
        0.0
    };
    json!({
        "total_events": total_events,
        "total_alerts": total_alerts,
        "false_positives": false_positives,
        "false_positive_rate": fpr,
        "log_path": log_path.display().to_string()
    })
}

const MCP_SERVER_INSTRUCTIONS: &str = "\
yu-control is the local Windows desktop-control MCP server for this machine (desktop_observe, desktop_act, desktop_verify_latent, desktop_macro, desktop_watch_check, desktop_memory_search, plus CAD/canvas/Office helpers).

Workflow rules:
1. Observe before acting: call desktop_observe first. It returns @uN (IUIAutomation) and @tN (WinRT OCR) anchors; pass these handles to desktop_act, for example command=\"click @u3\". Handles are snapshots and become stale after any screen change — call desktop_observe again instead of reusing an old handle.
2. desktop_observe is text-first and defaults include_image=false to save tokens. Set include_image=true only when you truly need pixels (layout, colour, verification); use desktop_verify_latent for numeric visual-change evidence instead.
3. Prefer desktop_act_and_verify for single-turn act + DINOv2 + Mini-JEPA verification (cuts MCP round-trips in half and returns structuredContent with verdict). Use desktop_act with dry_run=true when you only want to validate handle resolution. A large jepa_surprise (>0.03) without localized 3x3 patch confirmation means \"unexpected — look again\".
4. Read-only / cheap: desktop_watch_check, desktop_memory_search. desktop_macro defaults to preview only; set execute=true only after the preview matches.
5. File-producing helpers: cad_generate_dxf, canvas_draw_svg, canvas_trace_image, office_create_ppt/doc/excel. Confirm the path and expect an on-disk artifact.
6. Always cite actual tool outputs; never assume an action succeeded without observing the result.";

struct McpState {
    dxgi_slot: Option<DxgiScreenCapturer>,
    last_frame_jpg: Option<Vec<u8>>,
    last_mapping: Option<FrameMapping>,
    anchors: AnchorRegistry,
    verifier: RustDinov2Verifier,
    predictor: RustLatentPredictor,
}

impl McpState {
    fn new() -> Self {
        Self {
            dxgi_slot: None,
            last_frame_jpg: None,
            last_mapping: None,
            anchors: AnchorRegistry::default(),
            verifier: RustDinov2Verifier::new(None, 60, 0.06),
            predictor: RustLatentPredictor::new(None, 0.03),
        }
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "desktop_observe",
            "title": "Observe desktop (UIA + OCR anchors)",
            "description": "Capture the current Windows desktop via DXGI/GDI and extract structured IUIAutomation controls (@u1..) and zero-VRAM WinRT OCR text anchors (@t1..).",
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_image": {
                        "type": "boolean",
                        "description": "Include base64-encoded JPEG screenshot in the response (default: false to save tokens)."
                    },
                    "capture_mode": {
                        "type": "string",
                        "enum": ["primary", "active_window", "display"],
                        "description": "Screen capture scope (default: primary)."
                    },
                    "max_edge": {
                        "type": "integer",
                        "description": "Max image edge in pixels (default: 1280)."
                    }
                }
            }
        },
        {
            "name": "desktop_act",
            "title": "Act on desktop",
            "description": "Execute a Windows desktop action (supports @uN / @tN handles from desktop_observe, e.g. 'click @u3', or raw wire commands like 'click 640 360', 'type \"hello\"', 'hotkey ctrl+s', 'press enter'). Enforces Rust high-risk safety gate by default.",
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": false,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Action command to execute."
                    },
                    "dry_run": {
                        "type": "boolean",
                        "description": "Validate and resolve handles without injecting real input (default: false)."
                    },
                    "allow_high_risk": {
                        "type": "boolean",
                        "description": "Explicitly bypass the Rust high-risk gate (default: false)."
                    }
                },
                "required": ["command"]
            }
        },
        {
            "name": "desktop_act_and_verify",
            "title": "Act on desktop and verify result atomically",
            "description": "Atomic execute-then-verify primitive (inspired by UFO2 / Agent S2): resolves @uN/@tN handles, enforces Rust high-risk gate, executes the action, waits settle_ms, captures a post-action frame, and runs DINOv2 local 3x3 patch + Mini-JEPA surprise verification with cross-layout OOD guard in a single MCP round-trip.",
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": false,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Action command to execute (supports @uN / @tN handles)."
                    },
                    "settle_ms": {
                        "type": "integer",
                        "description": "Milliseconds to wait for UI settle before post-action capture (default: 180, range: 50..2000)."
                    },
                    "dry_run": {
                        "type": "boolean",
                        "description": "Resolve and validate without injecting input (default: false)."
                    },
                    "allow_high_risk": {
                        "type": "boolean",
                        "description": "Explicitly bypass the Rust high-risk gate (default: false)."
                    }
                },
                "required": ["command"]
            }
        },
        {
            "name": "desktop_verify_latent",
            "title": "Verify latent state",
            "description": "Capture a post-action frame and compute zero-VRAM DINOv2-small semantic drift (and Mini-JEPA surprise when latent_predictor.onnx is installed) against the last observed frame.",
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Optional action command just executed (used for local focus patch and Mini-JEPA surprise)."
                    }
                }
            }
        },
        {
            "name": "desktop_macro",
            "title": "Match or run local macro",
            "description": "Match or execute a zero-VLM local macro recorded by yu-control.",
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": false,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "Natural language task description to match against local macros."
                    },
                    "execute": {
                        "type": "boolean",
                        "description": "Execute matched macro immediately (default: false, inspect only)."
                    }
                },
                "required": ["goal"]
            }
        },
        {
            "name": "desktop_watch_check",
            "title": "Watch screen keywords",
            "description": "Zero-token visual sentinel check: inspect foreground window title and WinRT OCR text for any target keywords.",
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Keywords to search for on screen (case-insensitive)."
                    }
                },
                "required": ["keywords"]
            }
        },
        {
            "name": "cad_generate_dxf",
            "title": "Generate DXF CAD drawing",
            "description": "Generate a millimeter-accurate AC1009 DXF CAD drawing natively in Rust (zero Python dependency) from structured layers and geometric entities (line, rect, circle, arc, polyline, text).",
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "blueprint": {
                        "type": "object",
                        "description": "CadBlueprint JSON object with title, units, layers, and entities."
                    },
                    "out_path": {
                        "type": "string",
                        "description": "Optional output .dxf file path."
                    }
                },
                "required": ["blueprint"]
            }
        },
        {
            "name": "canvas_draw_svg",
            "title": "Draw SVG on screen",
            "description": "Parse standard <svg> markup (Bezier C/Q paths, circles, rects, polygons) and smoothly draw it onto a screen canvas rectangle via Win32 SendInput, also saving the .svg file.",
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": false,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "svg": { "type": "string", "description": "Valid <svg>...</svg> markup." },
                    "canvas_x": { "type": "integer", "description": "Target canvas left X in screen pixels." },
                    "canvas_y": { "type": "integer", "description": "Target canvas top Y in screen pixels." },
                    "canvas_w": { "type": "integer", "description": "Target canvas width in pixels." },
                    "canvas_h": { "type": "integer", "description": "Target canvas height in pixels." },
                    "dry_run": { "type": "boolean", "description": "Parse and save SVG without real mouse drawing (default: false)." }
                },
                "required": ["svg"]
            }
        },
        {
            "name": "canvas_trace_image",
            "title": "Vectorize image into strokes",
            "description": "Pure-Rust image-to-strokes vectorizer (Canny + Zhang-Suen skeleton thinning + Douglas-Peucker + Chaikin smooth). Converts any illustration/photo into ordered vector strokes, saves .svg/.jpg, and optionally traces onto a screen canvas.",
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": false,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_path": { "type": "string", "description": "Absolute path to source PNG/JPG/WEBP image." },
                    "max_edge": { "type": "integer", "description": "Working resolution max edge (default: 320)." },
                    "max_strokes": { "type": "integer", "description": "Maximum strokes to retain (default: 180)." },
                    "draw_on_canvas": { "type": "boolean", "description": "Whether to execute real mouse strokes on screen (default: false)." },
                    "canvas_x": { "type": "integer" },
                    "canvas_y": { "type": "integer" },
                    "canvas_w": { "type": "integer" },
                    "canvas_h": { "type": "integer" }
                },
                "required": ["image_path"]
            }
        },
        {
            "name": "desktop_memory_search",
            "title": "Search desktop memory",
            "description": "Search local pure-Rust desktop long-horizon memory (window titles, OCR snippets, and DINOv2 visual vectors) with zero cloud API cost.",
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Keywords to search across past screens and windows." },
                    "since_minutes": { "type": "integer", "description": "Optional lookback window in minutes." },
                    "limit": { "type": "integer", "description": "Maximum results (default: 8)." }
                },
                "required": ["query"]
            }
        },
        {
            "name": "office_create_ppt",
            "title": "Create PowerPoint deck",
            "description": "Generate a styled 16:9 PowerPoint (.pptx) + interactive HTML deck supporting 6 commercial layouts (cover, metrics, two_column, timeline, table, bullets) and 3 themes (obsidian, executive, editorial).",
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": { "type": "object", "description": "Presentation JSON spec with title, theme, and slides array." },
                    "out_path": { "type": "string", "description": "Optional output .pptx path." }
                },
                "required": ["spec"]
            }
        },
        {
            "name": "office_create_doc",
            "title": "Create Word document",
            "description": "Generate a structured Word (.docx) + Markdown (.md) report/article with executive summary, headings, paragraphs, bullets, and tables.",
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": { "type": "object", "description": "Document JSON spec with title, summary, and sections array." },
                    "out_path": { "type": "string", "description": "Optional output .docx path." }
                },
                "required": ["spec"]
            }
        },
        {
            "name": "office_create_excel",
            "title": "Create Excel workbook",
            "description": "Generate a styled Excel (.xlsx) workbook with frozen headers, zebra rows, auto-widths, native formulas, and embedded charts.",
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": { "type": "object", "description": "Workbook JSON spec with title and sheets array." },
                    "out_path": { "type": "string", "description": "Optional output .xlsx path." }
                },
                "required": ["spec"]
            }
        }
    ])
}

fn handle_tool_call(name: &str, args: &Value, state: &mut McpState) -> Value {
    match name {
        "desktop_observe" => {
            let include_image = args
                .get("include_image")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mode = args
                .get("capture_mode")
                .and_then(Value::as_str)
                .unwrap_or("primary");
            let max_edge = args
                .get("max_edge")
                .and_then(Value::as_u64)
                .unwrap_or(1280)
                .clamp(640, 1920) as u32;

            let frame = match capture_screen_with_fallback(&mut state.dxgi_slot, mode, 0, max_edge, 64) {
                Ok(f) => f,
                Err(e) => {
                    return json!({
                        "isError": true,
                        "content": [{ "type": "text", "text": format!("Screen capture failed: {e}") }]
                    });
                }
            };

            let include_ocr = args
                .get("include_ocr")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let fg_title = foreground_window_title();
            let (uia, uia_cache_hit) = capture_foreground_uia_anchors_cached(frame.mapping, 32, 120);
            let ocr = if include_ocr {
                extract_som_markers_from_jpeg(&frame.jpeg_bytes, 48)
            } else {
                Vec::new()
            };

            let uia_tuples: Vec<(String, String, i32, i32)> = uia
                .iter()
                .map(|a| (a.role.to_string(), a.name.clone(), a.cx, a.cy))
                .collect();
            let ocr_tuples: Vec<(String, i32, i32)> = ocr
                .iter()
                .map(|m| (m.text.clone(), m.cx, m.cy))
                .collect();
            let fused = fuse_uia_and_ocr_anchors(&uia_tuples, &ocr_tuples, 28);

            let mut map: HashMap<String, (i32, i32)> = HashMap::new();
            let mut uia_items = Vec::with_capacity(fused.uia.len());
            for (idx, a) in fused.uia.iter().enumerate() {
                let handle = format!("@u{}", idx + 1);
                map.insert(handle.clone(), (a.cx, a.cy));
                uia_items.push(json!({
                    "handle": handle,
                    "role": a.role,
                    "name": a.name,
                    "x": a.cx,
                    "y": a.cy
                }));
            }

            let mut ocr_items = Vec::with_capacity(fused.ocr.len());
            for (idx, m) in fused.ocr.iter().enumerate() {
                let handle = format!("@t{}", idx + 1);
                map.insert(handle.clone(), (m.cx, m.cy));
                ocr_items.push(json!({
                    "handle": handle,
                    "text": m.text,
                    "x": m.cx,
                    "y": m.cy
                }));
            }

            state.anchors = AnchorRegistry::from_map(map);
            state.last_mapping = Some(frame.mapping);
            state.last_frame_jpg = Some(frame.jpeg_bytes.clone());

            let ocr_joined: String = ocr
                .iter()
                .map(|m| m.text.as_str())
                .collect::<Vec<&str>>()
                .join(" ");
            let _ = append_memory_entry(
                &default_memory_path(),
                &fg_title,
                &ocr_joined,
                "",
                Vec::new(),
            );

            let summary = json!({
                "backend": frame.backend,
                "foreground_window": fg_title,
                "frame_w": frame.mapping.frame_w,
                "frame_h": frame.mapping.frame_h,
                "uia_cache_hit": uia_cache_hit,
                "deduped_ocr_count": fused.deduped_ocr_count,
                "uia_controls": uia_items,
                "ocr_anchors": ocr_items
            });

            let mut content = vec![json!({
                "type": "text",
                "text": serde_json::to_string_pretty(&summary).unwrap_or_default()
            })];
            if include_image {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&frame.jpeg_bytes);
                content.push(json!({
                    "type": "image",
                    "data": b64,
                    "mimeType": "image/jpeg"
                }));
            }
            json!({
                "content": content,
                "structuredContent": summary
            })
        }

        "desktop_act" => {
            let raw_cmd = args
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if raw_cmd.is_empty() {
                return json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": "Missing required parameter: command" }]
                });
            }
            let dry_run = args.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
            let allow_high_risk = args
                .get("allow_high_risk")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let resolved = resolve_anchor_command(raw_cmd, &state.anchors);
            let fg_title = foreground_window_title();
            if !dry_run && !allow_high_risk {
                if let Some((risk_title, detail)) = assess_command_risk(&resolved, &fg_title) {
                    return json!({
                        "isError": true,
                        "content": [{
                            "type": "text",
                            "text": format!("BLOCKED by Rust high-risk gate ({risk_title}): {detail}. Resolved command: `{resolved}`. Pass allow_high_risk=true only with explicit user confirmation.")
                        }]
                    });
                }
            }

            match execute_mcp_desktop_action(&resolved, state.last_mapping, dry_run) {
                Ok(()) => {
                    if !dry_run {
                        invalidate_uia_cache();
                    }
                    let payload = json!({
                        "ok": true,
                        "dry_run": dry_run,
                        "input": raw_cmd,
                        "resolved": resolved,
                        "foreground_window": fg_title
                    });
                    json!({
                        "content": [{
                            "type": "text",
                            "text": serde_json::to_string(&payload).unwrap_or_default()
                        }],
                        "structuredContent": payload
                    })
                }
                Err(e) => json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": format!("Action failed: {e}") }]
                }),
            }
        }

        "desktop_act_and_verify" => {
            let raw_cmd = args
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if raw_cmd.is_empty() {
                return json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": "Missing required parameter: command" }]
                });
            }
            let dry_run = args.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
            let allow_high_risk = args
                .get("allow_high_risk")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let settle_ms = args
                .get("settle_ms")
                .and_then(Value::as_u64)
                .unwrap_or(180)
                .clamp(50, 2000);

            let resolved = resolve_anchor_command(raw_cmd, &state.anchors);
            let fg_title = foreground_window_title();
            if !dry_run && !allow_high_risk {
                if let Some((risk_title, detail)) = assess_command_risk(&resolved, &fg_title) {
                    return json!({
                        "isError": true,
                        "content": [{
                            "type": "text",
                            "text": format!("BLOCKED by Rust high-risk gate ({risk_title}): {detail}. Resolved command: `{resolved}`.")
                        }]
                    });
                }
            }

            if dry_run {
                let payload = json!({
                    "ok": true,
                    "dry_run": true,
                    "input": raw_cmd,
                    "resolved": resolved,
                    "foreground_window": fg_title,
                    "verdict": "dry_run_ok"
                });
                return json!({
                    "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }],
                    "structuredContent": payload
                });
            }

            // Capture baseline if none cached yet
            let pre_jpg = if let Some(jpg) = state.last_frame_jpg.clone() {
                jpg
            } else {
                match capture_screen_with_fallback(&mut state.dxgi_slot, "primary", 0, 1280, 64) {
                    Ok(f) => {
                        state.last_mapping = Some(f.mapping);
                        f.jpeg_bytes
                    }
                    Err(e) => {
                        return json!({
                            "isError": true,
                            "content": [{ "type": "text", "text": format!("Baseline capture failed: {e}") }]
                        });
                    }
                }
            };

            let pre_emb = if state.predictor.is_model_present() {
                state.verifier.encode_jpeg(&pre_jpg).ok()
            } else {
                None
            };
            let imagination = pre_emb
                .as_ref()
                .and_then(|e| state.predictor.imagine_next(&e.cls, &resolved).ok());

            if let Err(e) = execute_mcp_desktop_action(&resolved, state.last_mapping, false) {
                return json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": format!("Action failed: {e}") }]
                });
            }

            std::thread::sleep(std::time::Duration::from_millis(settle_ms));
            let post_frame = match capture_screen_with_fallback(&mut state.dxgi_slot, "primary", 0, 1280, 64) {
                Ok(f) => f,
                Err(e) => {
                    return json!({
                        "isError": true,
                        "content": [{ "type": "text", "text": format!("Post-action capture failed: {e}") }]
                    });
                }
            };

            let focus_xy = extract_focus_norm_xy(&resolved, state.last_mapping);
            let delta = state
                .verifier
                .compare_frames(&pre_jpg, &post_frame.jpeg_bytes, focus_xy)
                .ok();
            let surprise = if state.predictor.is_model_present() {
                if let (Ok(e_pre), Ok(e_post)) = (
                    state.verifier.encode_jpeg(&pre_jpg),
                    state.verifier.encode_jpeg(&post_frame.jpeg_bytes),
                ) {
                    state
                        .predictor
                        .compute_surprise(&e_pre.cls, &resolved, &e_post.cls)
                        .ok()
                } else {
                    None
                }
            } else {
                None
            };

            state.last_frame_jpg = Some(post_frame.jpeg_bytes);
            state.last_mapping = Some(post_frame.mapping);

            let global_d = delta.as_ref().map(|d| d.global_distance).unwrap_or(0.0);
            let local_d = delta.as_ref().and_then(|d| d.local_distance);
            let eff_d = delta.as_ref().map(|d| d.effective_distance).unwrap_or(0.0);
            let meaningful = delta.as_ref().map(|d| d.meaningful_change).unwrap_or(false);
            let ood_suppressed = local_d
                .is_some_and(|ld| ld >= 0.012 && ld >= global_d * 3.0 && global_d < 0.03);
            let raw_anom = surprise.as_ref().is_some_and(|s| s.anomalous);
            let verdict = if raw_anom && !ood_suppressed {
                "anomalous_surprise"
            } else if raw_anom && ood_suppressed {
                "ood_local_verified"
            } else if meaningful {
                "verified_change"
            } else {
                "no_visual_change"
            };

            let likely_noop = imagination.as_ref().is_some_and(|i| i.likely_noop);
            let nearby_candidates: Vec<Value> = if likely_noop {
                let parts: Vec<&str> = resolved.split_whitespace().collect();
                if parts.len() >= 3 {
                    if let (Ok(cx), Ok(cy)) = (parts[1].parse::<i32>(), parts[2].parse::<i32>()) {
                        state
                            .anchors
                            .nearby(cx, cy, 180, 6)
                            .into_iter()
                            .map(|(h, x, y, dist_px)| {
                                json!({ "handle": h, "x": x, "y": y, "dist_px": dist_px })
                            })
                            .collect()
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

            // Log MPC pre-action alert vs actual post-action change to compute live false-positive rate
            let mpc_alert_stats = record_mpc_alert_telemetry(
                &resolved,
                imagination.as_ref().map(|i| i.expected_delta),
                likely_noop,
                eff_d,
                meaningful,
            );

            let payload = json!({
                "ok": true,
                "dry_run": false,
                "input": raw_cmd,
                "resolved": resolved,
                "foreground_window": foreground_window_title(),
                "jepa_backend": state.predictor.active_backend_label(),
                "pre_action_backend": imagination.as_ref().map(|i| i.backend),
                "pre_action_imagine_ms": imagination.as_ref().map(|i| i.elapsed_ms),
                "pre_action_expected_delta": imagination.as_ref().map(|i| i.expected_delta),
                "pre_action_likely_noop": likely_noop,
                "nearby_candidates": nearby_candidates,
                "mpc_alert_stats": mpc_alert_stats,
                "global_distance": global_d,
                "local_distance": local_d,
                "effective_distance": eff_d,
                "meaningful_change": meaningful,
                "jepa_surprise": surprise.as_ref().map(|s| s.surprise),
                "jepa_anomalous": raw_anom && !ood_suppressed,
                "ood_suppressed": ood_suppressed,
                "verdict": verdict
            });
            json!({
                "content": [{ "type": "text", "text": serde_json::to_string_pretty(&payload).unwrap_or_default() }],
                "structuredContent": payload
            })
        }

        "desktop_verify_latent" => {
            let Some(pre_jpg) = state.last_frame_jpg.clone() else {
                return json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": "No baseline frame cached. Call desktop_observe first." }]
                });
            };
            let action = args.get("action").and_then(Value::as_str).unwrap_or("");
            let post_frame = match capture_screen_with_fallback(&mut state.dxgi_slot, "primary", 0, 1280, 64) {
                Ok(f) => f,
                Err(e) => {
                    return json!({
                        "isError": true,
                        "content": [{ "type": "text", "text": format!("Post-action capture failed: {e}") }]
                    });
                }
            };

            let focus_xy = extract_focus_norm_xy(action, state.last_mapping);
            let delta = match state
                .verifier
                .compare_frames(&pre_jpg, &post_frame.jpeg_bytes, focus_xy)
            {
                Ok(d) => d,
                Err(e) => {
                    return json!({
                        "isError": true,
                        "content": [{ "type": "text", "text": format!("DINOv2 verification unavailable: {e}") }]
                    });
                }
            };

            let surprise = if !action.is_empty() && state.predictor.is_model_present() {
                if let (Ok(e_pre), Ok(e_post)) = (
                    state.verifier.encode_jpeg(&pre_jpg),
                    state.verifier.encode_jpeg(&post_frame.jpeg_bytes),
                ) {
                    state
                        .predictor
                        .compute_surprise(&e_pre.cls, action, &e_post.cls)
                        .ok()
                } else {
                    None
                }
            } else {
                None
            };

            state.last_frame_jpg = Some(post_frame.jpeg_bytes);
            state.last_mapping = Some(post_frame.mapping);

            let out = json!({
                "global_distance": delta.global_distance,
                "local_distance": delta.local_distance,
                "effective_distance": delta.effective_distance,
                "meaningful_change": delta.meaningful_change,
                "elapsed_ms": delta.elapsed_ms,
                "jepa_surprise": surprise.as_ref().map(|s| s.surprise),
                "jepa_anomalous": surprise.as_ref().map(|s| s.anomalous),
                "vram_mb": 0
            });
            json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&out).unwrap_or_default()
                }]
            })
        }

        "desktop_macro" => {
            let goal = args.get("goal").and_then(Value::as_str).unwrap_or("").trim();
            let execute = args.get("execute").and_then(Value::as_bool).unwrap_or(false);
            let macros_path = default_macros_path();
            let Some(entry) = match_local_macro(&macros_path, goal, 2) else {
                return json!({
                    "content": [{ "type": "text", "text": json!({ "matched": false, "goal": goal }).to_string() }]
                });
            };
            if execute {
                let fg_title = foreground_window_title();
                for cmd in &entry.actions {
                    if let Some((risk_title, _)) = assess_command_risk(cmd, &fg_title) {
                        return json!({
                            "isError": true,
                            "content": [{ "type": "text", "text": format!("Macro blocked by high-risk gate ({risk_title}): {cmd}") }]
                        });
                    }
                    if let Err(e) = execute_mcp_desktop_action(cmd, state.last_mapping, false) {
                        return json!({
                            "isError": true,
                            "content": [{ "type": "text", "text": format!("Macro step `{cmd}` failed: {e}") }]
                        });
                    }
                }
            }
            json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&json!({
                        "matched": true,
                        "executed": execute,
                        "goal": entry.raw_goal,
                        "actions": entry.actions
                    })).unwrap_or_default()
                }]
            })
        }

        "desktop_watch_check" => {
            let keywords: Vec<String> = args
                .get("keywords")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            let frame = match capture_screen_with_fallback(&mut state.dxgi_slot, "primary", 0, 1280, 62) {
                Ok(f) => f,
                Err(e) => {
                    return json!({
                        "isError": true,
                        "content": [{ "type": "text", "text": format!("Watch capture failed: {e}") }]
                    });
                }
            };
            let fg_title = foreground_window_title();
            let ocr = extract_som_markers_from_jpeg(&frame.jpeg_bytes, 60);
            let mut hits = Vec::new();
            for kw in &keywords {
                if fg_title.to_ascii_lowercase().contains(kw) {
                    hits.push(json!({ "keyword": kw, "source": "window_title", "text": fg_title }));
                }
                for m in &ocr {
                    if m.text.to_ascii_lowercase().contains(kw) {
                        hits.push(json!({ "keyword": kw, "source": "ocr", "text": m.text, "x": m.cx, "y": m.cy }));
                        break;
                    }
                }
            }
            json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&json!({
                        "triggered": !hits.is_empty(),
                        "foreground_window": fg_title,
                        "hits": hits
                    })).unwrap_or_default()
                }]
            })
        }

        "cad_generate_dxf" => {
            let Some(bp_val) = args.get("blueprint").cloned() else {
                return json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": "Missing required parameter: blueprint" }]
                });
            };
            let bp: CadBlueprint = match serde_json::from_value(bp_val) {
                Ok(v) => v,
                Err(e) => {
                    return json!({
                        "isError": true,
                        "content": [{ "type": "text", "text": format!("Invalid CAD blueprint: {e}") }]
                    });
                }
            };
            let out_path = args
                .get("out_path")
                .and_then(Value::as_str)
                .map(std::path::PathBuf::from);
            match write_blueprint_to_dxf(&bp, out_path.as_deref()) {
                Ok(rep) => json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&rep).unwrap_or_default()
                    }]
                }),
                Err(e) => json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": format!("DXF generation failed: {e}") }]
                }),
            }
        }

        "canvas_draw_svg" => {
            let svg = args.get("svg").and_then(Value::as_str).unwrap_or("");
            if svg.trim().is_empty() {
                return json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": "Missing required parameter: svg" }]
                });
            }
            let cx = args.get("canvas_x").and_then(Value::as_i64).unwrap_or(400) as i32;
            let cy = args.get("canvas_y").and_then(Value::as_i64).unwrap_or(200) as i32;
            let cw = args.get("canvas_w").and_then(Value::as_i64).unwrap_or(560) as i32;
            let ch = args.get("canvas_h").and_then(Value::as_i64).unwrap_or(480) as i32;
            let dry_run = args.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
            let svg_path = save_svg_artifact(svg, "mcp_sketch").unwrap_or_default();
            match draw_svg_on_screen_rect(svg, cx, cy, cw, ch, dry_run) {
                Ok((strokes, points)) => json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&json!({
                            "ok": true,
                            "dry_run": dry_run,
                            "strokes": strokes,
                            "points": points,
                            "svg_path": svg_path
                        })).unwrap_or_default()
                    }]
                }),
                Err(e) => json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": format!("SVG draw failed: {e}") }]
                }),
            }
        }

        "canvas_trace_image" => {
            let img_path = args.get("image_path").and_then(Value::as_str).unwrap_or("").trim();
            if img_path.is_empty() {
                return json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": "Missing required parameter: image_path" }]
                });
            }
            let max_edge = args.get("max_edge").and_then(Value::as_u64).unwrap_or(320) as u32;
            let max_strokes = args.get("max_strokes").and_then(Value::as_u64).unwrap_or(180) as usize;
            let draw = args.get("draw_on_canvas").and_then(Value::as_bool).unwrap_or(false);
            let rect = if draw {
                Some((
                    args.get("canvas_x").and_then(Value::as_i64).unwrap_or(400) as i32,
                    args.get("canvas_y").and_then(Value::as_i64).unwrap_or(200) as i32,
                    args.get("canvas_w").and_then(Value::as_i64).unwrap_or(560) as i32,
                    args.get("canvas_h").and_then(Value::as_i64).unwrap_or(480) as i32,
                ))
            } else {
                None
            };
            match vectorize_image_file(std::path::Path::new(img_path), max_edge, max_strokes, rect, !draw) {
                Ok(rep) => json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&rep).unwrap_or_default()
                    }]
                }),
                Err(e) => json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": format!("Image trace failed: {e}") }]
                }),
            }
        }

        "desktop_memory_search" => {
            let query = args.get("query").and_then(Value::as_str).unwrap_or("");
            let since = args.get("since_minutes").and_then(Value::as_u64);
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
            let hits = search_memory(&default_memory_path(), query, None, since, limit);
            json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&json!({
                        "query": query,
                        "count": hits.len(),
                        "hits": hits
                    })).unwrap_or_default()
                }]
            })
        }

        "office_create_ppt" | "office_create_doc" | "office_create_excel" => {
            let kind = match name {
                "office_create_ppt" => "ppt",
                "office_create_doc" => "doc",
                _ => "excel",
            };
            let Some(spec) = args.get("spec") else {
                return json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": "Missing required parameter: spec" }]
                });
            };
            let out_path = args.get("out_path").and_then(Value::as_str);
            match generate_office_artifact(kind, spec, out_path) {
                Ok(val) => json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                    }]
                }),
                Err(e) => json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": format!("Office {kind} generation failed: {e}") }]
                }),
            }
        }

        _ => json!({
            "isError": true,
            "content": [{ "type": "text", "text": format!("Unknown tool: {name}") }]
        }),
    }
}

fn extract_focus_norm_xy(action: &str, mapping: Option<FrameMapping>) -> Option<(f32, f32)> {
    let parts: Vec<&str> = action.split_whitespace().collect();
    if parts.len() >= 3 {
        let verb = parts[0].to_ascii_lowercase();
        if matches!(verb.as_str(), "click" | "double_click" | "right_click" | "move") {
            if let (Ok(x), Ok(y)) = (parts[1].parse::<f32>(), parts[2].parse::<f32>()) {
                let (fw, fh) = mapping
                    .map(|m| (m.frame_w.max(1) as f32, m.frame_h.max(1) as f32))
                    .unwrap_or((1280.0, 720.0));
                return Some(((x / fw).clamp(0.0, 0.999), (y / fh).clamp(0.0, 0.999)));
            }
        }
    }
    None
}

fn handle_jsonrpc_message(req: &Value, state: &mut McpState) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id.unwrap_or(Value::Null),
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "yu-control",
                    "title": "yu-control Desktop",
                    "description": "Local Windows desktop control: screen observation, UIA/OCR anchors, actions, latent verification and Office/CAD helpers.",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "instructions": MCP_SERVER_INSTRUCTIONS
            }
        })),
        "notifications/initialized" => None,
        "notifications/cancelled" => {
            let _ = global_revision_controller().cancel_active_task();
            let _ = release_all_inputs_and_verify();
            None
        }
        "ping" => Some(json!({
            "jsonrpc": "2.0",
            "id": id.unwrap_or(Value::Null),
            "result": {}
        })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id.unwrap_or(Value::Null),
            "result": {
                "tools": tool_definitions()
            }
        })),
        "tools/call" => {
            let params = req.get("params").cloned().unwrap_or(Value::Null);
            let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let result = handle_tool_call(tool_name, &args, state);
            Some(json!({
                "jsonrpc": "2.0",
                "id": id.unwrap_or(Value::Null),
                "result": result
            }))
        }
        _ => id.map(|req_id| {
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {method}")
                }
            })
        }),
    }
}

/// Run native Rust MCP server over stdio JSON-RPC 2.0 (`yu-island.exe --mcp`).
pub fn run_mcp_stdio_server() {
    if let Err(e) = safe_initialize_input_state() {
        eprintln!("[MCP-SAFE] startup input state remained Unknown: {e}");
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut state = McpState::new();

    for line in stdin.lock().lines() {
        let Ok(raw) = line else {
            break;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                let _ = writeln!(out, "{err_resp}");
                let _ = out.flush();
                continue;
            }
        };
        if let Some(resp) = handle_jsonrpc_message(&req, &mut state) {
            let _ = writeln!(out, "{resp}");
            let _ = out.flush();
        }
    }
    let _ = global_revision_controller().cancel_active_task();
    let _ = release_all_inputs_and_verify();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_initialize_and_tools_list_conform_to_jsonrpc() {
        let mut state = McpState::new();
        let init_req = json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} });
        let init_resp = handle_jsonrpc_message(&init_req, &mut state).expect("init response");
        assert_eq!(init_resp["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(init_resp["result"]["serverInfo"]["name"], "yu-control");
        assert_eq!(init_resp["result"]["serverInfo"]["title"], "yu-control Desktop");
        let instructions = init_resp["result"]["instructions"].as_str().unwrap_or("");
        assert!(instructions.contains("desktop_observe"));
        assert!(instructions.contains("jepa_surprise"));

        let list_req = json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" });
        let list_resp = handle_jsonrpc_message(&list_req, &mut state).expect("tools/list response");
        let tools = list_resp["result"]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 13);
        for t in tools {
            assert!(t["title"].as_str().is_some_and(|s| !s.is_empty()));
            assert!(t["annotations"].is_object());
        }
        assert_eq!(tools[0]["annotations"]["readOnlyHint"], true);
        assert_eq!(tools[1]["annotations"]["destructiveHint"], true);
        assert_eq!(tools[2]["name"], "desktop_act_and_verify");
    }

    #[test]
    fn mcp_desktop_act_blocks_high_risk_and_resolves_handles_in_dry_run() {
        let mut state = McpState::new();
        let mut map = HashMap::new();
        map.insert("@u3".to_string(), (420, 310));
        state.anchors = AnchorRegistry::from_map(map);

        let dry_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "desktop_act",
                "arguments": { "command": "click @u3", "dry_run": true }
            }
        });
        let dry_resp = handle_jsonrpc_message(&dry_req, &mut state).expect("dry response");
        let txt = dry_resp["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(txt.contains("click 420 310"), "unexpected dry response: {txt}");

        let risk_req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "desktop_act",
                "arguments": { "command": "hotkey alt+f4", "dry_run": false }
            }
        });
        let risk_resp = handle_jsonrpc_message(&risk_req, &mut state).expect("risk response");
        assert_eq!(risk_resp["result"]["isError"], true);

        let atomic_dry = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "desktop_act_and_verify",
                "arguments": { "command": "click @u3", "dry_run": true }
            }
        });
        let atomic_resp = handle_jsonrpc_message(&atomic_dry, &mut state).expect("atomic dry");
        assert_eq!(atomic_resp["result"]["structuredContent"]["verdict"], "dry_run_ok");
        assert_eq!(atomic_resp["result"]["structuredContent"]["resolved"], "click 420 310");
    }

    #[test]
    fn mcp_cancelled_notification_advances_revision() {
        let mut state = McpState::new();
        let before = global_revision_controller().current_revision();
        let cancel_req = json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": { "requestId": 99, "reason": "user_abort" }
        });
        let resp = handle_jsonrpc_message(&cancel_req, &mut state);
        assert!(resp.is_none());
        assert!(global_revision_controller().current_revision() > before);
    }

    #[test]
    fn mcp_desktop_act_blocks_when_input_state_unknown() {
        let _lease = global_sync_input_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let mut ledger = crate::win_input::InputLedger::default();
        // Force InputState::Unknown via simulated failed release (no OS SendInput invoked)
        let _ = crate::win_input::release_all_inputs_and_verify_with(&mut ledger, |_| 0, |_| 0);
        assert_eq!(current_input_state(), InputState::Unknown);
        let res = crate::win_input::execute_wire_command("press enter", None, false);
        assert!(res.is_err());
        assert!(res.unwrap_err().contains("UnknownInputState"));
    }
}
