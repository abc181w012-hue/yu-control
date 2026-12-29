use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::json;
use tauri::{AppHandle, Emitter};
use tokio::sync::mpsc;

use crate::action_parser::{parse_action_line, resolve_anchor_command, AnchorRegistry, ParsedAction};
use crate::cad_draw_engine::{
    draw_svg_on_screen_rect, extract_cad_blueprint_from_text, extract_svg_from_text,
    parse_svg_to_strokes, render_svg_preview_jpg, save_svg_artifact, validate_svg_quality,
    write_blueprint_to_dxf,
};
use crate::dxgi_capture::{capture_screen_with_fallback, DxgiScreenCapturer};
use crate::llm_client::{
    direct_specialist_completion, discover_local_specialist_config, stream_vision_actions,
    DirectLlmConfig, SpecialistKind,
};
use crate::macro_engine::{default_macros_path, record_macro_success};
use crate::memory_store::{default_memory_path, search_memory};
use crate::office_engine::generate_office_artifact;
use crate::ort_engine::{RustDinov2Verifier, RustLatentPredictor};
use crate::session_bridge::{assess_command_risk, SessionBridge};
use crate::win32_island::foreground_window_title;
use crate::win_input::{execute_wire_command, release_all_modifiers};
use crate::win_uia::{
    capture_foreground_uia_anchors_cached, format_uia_context, invalidate_uia_cache,
};
use crate::winrt_ocr::{extract_som_markers_from_jpeg, format_som_context};

/// Configurable execution budget replacing the legacy hardcoded 6-step cap (LL-0.9 Phase 2 P0).
#[derive(Debug, Clone, Copy)]
pub struct TaskBudget {
    pub max_steps: usize,
    pub max_actions: usize,
    pub max_wall_ms: u64,
    pub max_no_progress_steps: usize,
}

impl Default for TaskBudget {
    fn default() -> Self {
        Self {
            max_steps: 50,
            max_actions: 80,
            max_wall_ms: 120_000,
            max_no_progress_steps: 4,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Done,
    BlockedBySafety,
    RevisionSuperseded,
    Cancelled,
    BudgetExhausted,
    NoProgress,
}

/// Complete, validated action object tagged with task_id and monotonic revision.
#[derive(Debug, Clone)]
pub struct ActionEnvelope {
    pub action_id: u64,
    pub task_id: u64,
    pub revision: u64,
    pub action: ParsedAction,
}

/// Single authoritative revision/cancel/pause coordinator for Rust-side continuous execution.
pub struct TaskRevisionController {
    revision: AtomicU64,
    task_seq: AtomicU64,
    cancelled: AtomicBool,
    paused: AtomicBool,
}

#[allow(dead_code)]
impl TaskRevisionController {
    pub const fn new() -> Self {
        Self {
            revision: AtomicU64::new(0),
            task_seq: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
            paused: AtomicBool::new(false),
        }
    }

    pub fn begin_new_task(&self) -> (u64, u64) {
        let rev = self.revision.fetch_add(1, Ordering::AcqRel) + 1;
        let tid = self.task_seq.fetch_add(1, Ordering::AcqRel) + 1;
        self.cancelled.store(false, Ordering::Release);
        self.paused.store(false, Ordering::Release);
        (tid, rev)
    }

    pub fn cancel_active_task(&self) -> u64 {
        self.cancelled.store(true, Ordering::Release);
        self.paused.store(false, Ordering::Release);
        let rev = self.revision.fetch_add(1, Ordering::AcqRel) + 1;
        release_all_modifiers();
        rev
    }

    pub fn pause(&self) {
        self.paused.store(true, Ordering::Release);
        release_all_modifiers();
    }

    pub fn resume(&self) {
        self.paused.store(false, Ordering::Release);
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn current_revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    pub fn is_revision_current(&self, rev: u64) -> bool {
        !self.is_cancelled() && self.current_revision() == rev
    }
}

static GLOBAL_REVISION_CTRL: OnceLock<TaskRevisionController> = OnceLock::new();

pub fn global_revision_controller() -> &'static TaskRevisionController {
    GLOBAL_REVISION_CTRL.get_or_init(TaskRevisionController::new)
}

/// Evaluate whether an action envelope is permitted to execute under revision + safety rules.
pub fn authorize_action_envelope(
    ctrl: &TaskRevisionController,
    env: &ActionEnvelope,
    confirm_high_risk: bool,
    fg_title: &str,
) -> Result<(), StopReason> {
    if ctrl.is_cancelled() {
        return Err(StopReason::Cancelled);
    }
    if !ctrl.is_revision_current(env.revision) {
        return Err(StopReason::RevisionSuperseded);
    }
    if confirm_high_risk {
        if let ParsedAction::Wire(ref cmd) = env.action {
            if assess_command_risk(cmd, fg_title).is_some() {
                return Err(StopReason::BlockedBySafety);
            }
        }
    }
    Ok(())
}

const STANDALONE_SYSTEM_PROMPT: &str = "\
你的名字叫「鱼鱼」（yu-control），是驻留在用户 Windows 桌面顶部灵动岛中的纯 Rust 原生桌面智能体。与用户对话或被问到身份/名字时，自然地以「鱼鱼」自称。
根据当前桌面截图、UIA 控件句柄 (@u1..) 与 WinRT OCR 锚点 (@t1..)，逐行输出极简动作指令：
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
你是工业级 CAD 参数化制图引擎。请严格输出一个纯 JSON 对象（不要任何解释文字），单位默认毫米 (mm)。
重要：不要手动心算对称孔位，优先使用内置参数化工程原语 `corner_holes`、`bolt_circle`、`center_cross`、`dimension`：
标准范例（150x100mm 带四角安装孔与中心通孔的机械底板）：
{
  \"title\": \"baseplate_150x100\",
  \"units\": \"mm\",
  \"layers\": [{\"name\": \"OUTLINE\", \"color\": 7}, {\"name\": \"HOLES\", \"color\": 3}, {\"name\": \"CENTER\", \"color\": 1}, {\"name\": \"DIM\", \"color\": 2}],
  \"entities\": [
    {\"type\": \"rect\", \"x\": 0, \"y\": 0, \"w\": 150, \"h\": 100, \"layer\": \"OUTLINE\"},
    {\"type\": \"corner_holes\", \"x\": 0, \"y\": 0, \"w\": 150, \"h\": 100, \"inset_x\": 15, \"inset_y\": 15, \"r\": 6, \"layer\": \"HOLES\"},
    {\"type\": \"circle\", \"cx\": 75, \"cy\": 50, \"r\": 20, \"layer\": \"HOLES\"},
    {\"type\": \"center_cross\", \"cx\": 75, \"cy\": 50, \"len_x\": 162, \"len_y\": 112, \"layer\": \"CENTER\"},
    {\"type\": \"dimension\", \"x1\": 0, \"y1\": 100, \"x2\": 150, \"y2\": 100, \"offset\": 14, \"label\": \"150mm\", \"layer\": \"DIM\"},
    {\"type\": \"dimension\", \"x1\": 150, \"y1\": 0, \"x2\": 150, \"y2\": 100, \"offset\": -14, \"label\": \"100mm\", \"layer\": \"DIM\"}
  ]
}
全部支持图元：rect, rounded_rect(fillet_r), hatch_rect(spacing), circle, line, arc, polyline, text, corner_holes, bolt_circle(cx,cy,pcd,count,hole_r,start_deg), center_cross, dimension, title_block(drawing_no,title,scale,material)。建议始终在 entities 末尾附带一个 title_block。";

const SVG_SPECIALIST_PROMPT: &str = "\
你是专业极简矢量插画师。请严格输出一个完整 <svg viewBox=\"0 0 256 256\">...</svg>（不要解释文字）。
铁律：
1. 所有坐标必须严格落在 [24, 232] 安全画布内，严禁负数或超出 256；
2. 禁止实心大黑块，所有线条必须显式使用 fill=\"none\" stroke=\"#1e293b\" stroke-width=\"3\"；
3. 对称物体必须严格满足 x_right = 256 - x_left，中心轴 x = 128；
4. 用清晰的语义部件分层绘制（轮廓 -> 五官/结构 -> 细节装饰）。
高质量极简小猫范例参考结构：
<svg viewBox=\"0 0 256 256\">
  <path d=\"M 68 106 L 58 46 L 104 76 Q 128 68 152 76 L 198 46 L 188 106 C 204 128 202 178 176 198 C 154 214 102 214 80 198 C 54 178 52 128 68 106 Z\" fill=\"none\" stroke=\"#1e293b\" stroke-width=\"3\"/>
  <circle cx=\"98\" cy=\"132\" r=\"9\" fill=\"none\" stroke=\"#1e293b\" stroke-width=\"3\"/>
  <circle cx=\"158\" cy=\"132\" r=\"9\" fill=\"none\" stroke=\"#1e293b\" stroke-width=\"3\"/>
  <polygon points=\"128,150 120,141 136,141\" fill=\"none\" stroke=\"#1e293b\" stroke-width=\"3\"/>
  <path d=\"M 128 150 Q 118 164 106 160 M 128 150 Q 138 164 150 160\" fill=\"none\" stroke=\"#1e293b\" stroke-width=\"3\"/>
  <line x1=\"42\" y1=\"144\" x2=\"82\" y2=\"148\" stroke=\"#1e293b\" stroke-width=\"2.5\"/>
  <line x1=\"42\" y1=\"160\" x2=\"82\" y2=\"158\" stroke=\"#1e293b\" stroke-width=\"2.5\"/>
  <line x1=\"214\" y1=\"144\" x2=\"174\" y2=\"148\" stroke=\"#1e293b\" stroke-width=\"2.5\"/>
  <line x1=\"214\" y1=\"160\" x2=\"174\" y2=\"158\" stroke=\"#1e293b\" stroke-width=\"2.5\"/>
</svg>
请按同等几何精度与对称美学，根据用户主题全新创作。";

const PPT_SPECIALIST_PROMPT: &str = "\
你是咨询公司级 PPT 演示文稿架构师。严格输出合法纯 JSON 对象（不要解释文字，字符串内部禁止出现未转义英文双引号，引语一律使用中文「」），包含 5-7 页高信息密度幻灯片，禁止空洞套话：
{
  \"title\": \"主标题\",
  \"subtitle\": \"副标题\",
  \"theme\": \"obsidian\",
  \"slides\": [
    {\"layout\": \"cover\", \"title\": \"主标题\", \"subtitle\": \"副标题\", \"meta\": \"2026 年度方案\"},
    {\"layout\": \"metrics\", \"title\": \"核心量化成果\", \"metrics\": [{\"label\": \"指标名\", \"value\": \"99.2%\", \"detail\": \"说明\"}]},
    {\"layout\": \"two_column\", \"title\": \"现状痛点与重构方案\", \"left\": {\"heading\": \"现状痛点\", \"bullets\": [\"点1\"]}, \"right\": {\"heading\": \"解决方案\", \"bullets\": [\"点1\"]}},
    {\"layout\": \"timeline\", \"title\": \"实施路线图\", \"steps\": [{\"title\": \"阶段1\", \"detail\": \"说明\"}]},
    {\"layout\": \"table\", \"title\": \"关键数据对比\", \"headers\": [\"维度\", \"旧方案\", \"新方案\"], \"rows\": [[\"耗时\", \"3s\", \"64ms\"]]},
    {\"layout\": \"bullets\", \"title\": \"下一步行动\", \"bullets\": [\"行动1\"]}
  ]
}";

const DOC_SPECIALIST_PROMPT: &str = "\
你是资深行业研究员与专业写手。严格输出合法纯 JSON 对象（不要解释文字，字符串内部禁止出现未转义英文双引号，引语一律使用中文「」），观点锋利、数据具体、杜绝「综上所述/随着科技发展」等 AI 套话：
{
  \"title\": \"文档标题\",
  \"summary\": \"三句话以内高密度核心结论\",
  \"sections\": [
    {
      \"heading\": \"一、核心背景与问题拆解\",
      \"paragraphs\": [\"逻辑严密、有具体事实支撑的段落\"],
      \"bullets\": [\"可执行要点1\", \"可执行要点2\"],
      \"table\": {\"headers\": [\"维度\", \"指标\"], \"rows\": [[\"项1\", \"值1\"]]}
    }
  ]
}";

const EXCEL_SPECIALIST_PROMPT: &str = "\
你是高级财务与数据分析师。严格输出合法纯 JSON 对象（不要解释文字，字符串内部禁止出现未转义英文双引号），支持原生 Excel 公式（如 =SUM(B2:B5)）与自动内嵌图表：
{
  \"title\": \"报表标题\",
  \"sheets\": [
    {
      \"name\": \"汇总表\",
      \"headers\": [\"项目\", \"Q1\", \"Q2\", \"合计\"],
      \"rows\": [[\"研发\", 120, 150, \"=SUM(B2:C2)\"], [\"总计\", \"=SUM(B2:B2)\", \"=SUM(C2:C2)\", \"=SUM(D2:D2)\"]],
      \"chart\": true,
      \"chart_title\": \"季度对比\"
    }
  ]
}";

fn strip_trailing_commas(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut in_str = false;
    let mut escape = false;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if in_str {
            out.push(c);
            if escape {
                escape = false;
            } else if c == '\\' {
                escape = true;
            } else if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == ',' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && (chars[j] == '}' || chars[j] == ']') {
                i += 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

fn extract_json_object(raw: &str) -> Result<serde_json::Value, String> {
    let trimmed = raw.trim();
    let slice = if let Some(fence_start) = trimmed.find("```json") {
        let after = &trimmed[fence_start + 7..];
        if let Some(fence_end) = after.find("```") {
            after[..fence_end].trim()
        } else {
            after.trim()
        }
    } else {
        trimmed
    };
    let s = slice
        .find('{')
        .ok_or_else(|| "JSON start `{` not found".to_string())?;
    let e = slice
        .rfind('}')
        .ok_or_else(|| "JSON end `}` not found".to_string())?;
    let candidate = &slice[s..=e];
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(candidate) {
        return Ok(v);
    }
    let cleaned = strip_trailing_commas(candidate);
    serde_json::from_str::<serde_json::Value>(&cleaned)
        .map_err(|err| format!("JSON parse failed: {err}"))
}

fn detect_specialist_intent(goal: &str, fg_title: &str) -> Option<SpecialistKind> {
    let g = goal.to_ascii_lowercase();
    let fg = fg_title.to_ascii_lowercase();
    if ["ppt", "幻灯片", "演示文稿", "汇报课件", "deck"].iter().any(|w| g.contains(w)) {
        return Some(SpecialistKind::Ppt);
    }
    if ["excel", "xlsx", "表格", "财务表", "统计表", "预算表", "报表"].iter().any(|w| g.contains(w)) {
        return Some(SpecialistKind::Excel);
    }
    if ["word", "docx", "写一篇", "写份", "撰写", "方案书", "报告", "总结", "文章", "公文", "演讲稿"]
        .iter()
        .any(|w| g.contains(w))
    {
        return Some(SpecialistKind::Doc);
    }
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

/// Detect spoken revoke / abort phrases during live partial speech.
pub fn is_revoke_utterance(text: &str) -> bool {
    let s = text.trim();
    if s.is_empty() {
        return false;
    }
    if matches!(s, "停" | "别" | "不" | "等等") {
        return true;
    }
    const ZH_REVOKES: &[&str] = &[
        "停一下", "停下", "停止", "别动", "别点", "别发", "别删", "别开", "不要", "不对",
        "错了", "取消", "算了", "等等", "等一下", "换一个", "重来", "先别",
    ];
    if ZH_REVOKES.iter().any(|kw| s.contains(kw)) {
        return true;
    }
    let low = s.to_ascii_lowercase();
    const EN_REVOKES: &[&str] = &[
        "stop",
        "cancel",
        "abort",
        "never mind",
        "nevermind",
        "scratch that",
        "no no",
        "wait no",
    ];
    EN_REVOKES.iter().any(|kw| low.contains(kw))
}

/// Longest common character prefix shared by two consecutive partial transcripts.
pub fn stable_common_prefix(prev: &str, curr: &str) -> String {
    let a = prev.trim();
    let b = curr.trim();
    if a.is_empty() || b.is_empty() {
        return String::new();
    }
    let prefix: String = a
        .chars()
        .zip(b.chars())
        .take_while(|(ca, cb)| ca == cb)
        .map(|(ca, _)| ca)
        .collect();
    prefix
        .trim_end_matches(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '。' | '，' | '！' | '？' | ',' | '.' | '!' | '?' | '…' | '~' | '～' | '、'
                )
        })
        .to_string()
}

/// Only reversible / non-destructive preparation verbs may fire during partial speech.
pub fn is_safe_partial_wire_cmd(line: &str) -> bool {
    let verb = line
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        verb.as_str(),
        "open_app" | "open_url" | "scroll" | "move" | "focus" | "draw" | "highlight" | "clear"
    )
}

pub async fn run_standalone_rust_partial_goal(
    app: AppHandle,
    bridge: Arc<SessionBridge>,
    cfg: DirectLlmConfig,
    stable_prefix: String,
    already_executed: Vec<String>,
    cancel_flag: Arc<AtomicBool>,
) -> Result<Vec<String>, String> {
    if cancel_flag.load(Ordering::Relaxed) {
        return Ok(Vec::new());
    }
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("Partial HTTP client error: {e}"))?;

    let (cap_mode, cap_disp, cap_edge, cap_qual) = {
        let c = bridge.capture_cfg.lock().unwrap_or_else(|e| e.into_inner());
        (c.mode.clone(), c.display, c.max_edge.min(800), c.jpeg_quality.min(45))
    };
    let frame = tokio::task::spawn_blocking(move || {
        let mut slot: Option<DxgiScreenCapturer> = None;
        capture_screen_with_fallback(&mut slot, &cap_mode, cap_disp, cap_edge, cap_qual)
    })
    .await
    .map_err(|e| format!("Capture join error: {e}"))??;

    if cancel_flag.load(Ordering::Relaxed) {
        return Ok(Vec::new());
    }
    let mapping = frame.mapping;
    let mut user_prompt = format!(
        "[PARTIAL_SPEECH 实时抢跑模式]\n用户仍在说话，已稳定的指令前缀：{stable_prefix}\n\
        规则：仅允许输出可撤销准备动作（open_app / open_url / scroll / move / focus），\
        禁止发送、删除、支付、点击提交或输入敏感文本；若意图尚不完整或动作已执行，直接输出 noop 继续听。\n"
    );
    if !already_executed.is_empty() {
        user_prompt.push_str("本句已执行过的动作（严禁重复）：\n");
        for cmd in &already_executed {
            user_prompt.push_str(&format!("- {cmd}\n"));
        }
    }

    let mut parsed_actions: Vec<ParsedAction> = Vec::new();
    let _ = stream_vision_actions(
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

    let mut newly_executed: Vec<String> = Vec::new();
    for act in parsed_actions {
        if cancel_flag.load(Ordering::Relaxed) {
            break;
        }
        if let ParsedAction::Wire(raw_line) = act {
            let line = raw_line.trim().to_string();
            if !is_safe_partial_wire_cmd(&line) {
                continue;
            }
            let norm = line.to_ascii_lowercase();
            if already_executed.iter().any(|x| x.to_ascii_lowercase() == norm)
                || newly_executed.iter().any(|x| x.to_ascii_lowercase() == norm)
            {
                continue;
            }
            let is_dry = bridge.current_snapshot().interaction_mode != "drive";
            let line_exec = line.clone();
            let res = tokio::task::spawn_blocking(move || {
                execute_wire_command(&line_exec, Some(mapping), is_dry)
            })
            .await
            .unwrap_or_else(|e| Err(format!("exec join error: {e}")));
            if res.is_ok() {
                newly_executed.push(line.clone());
                let _ = app.emit_to(
                    "island",
                    "island://bubble",
                    json!({ "text": format!("抢跑执行：{line}"), "kind": "reply" }),
                );
            }
        }
    }
    Ok(newly_executed)
}

pub async fn run_standalone_rust_goal(
    app: AppHandle,
    bridge: Arc<SessionBridge>,
    cfg: DirectLlmConfig,
    goal: String,
) -> Result<(), String> {
    run_standalone_rust_goal_with_prior(app, bridge, cfg, goal, Vec::new()).await
}

pub async fn run_standalone_rust_goal_with_prior(
    app: AppHandle,
    bridge: Arc<SessionBridge>,
    cfg: DirectLlmConfig,
    goal: String,
    prior_executed: Vec<String>,
) -> Result<(), String> {
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| format!("Standalone HTTP client error: {e}"))?;

    // 专业快路径：CAD 参数化 DXF 引擎 / SVG 贝塞尔绘笔引擎（优先自动路由本地 LM Studio 专用模型）
    let fg_title_init = foreground_window_title();
    if let Some(kind) = detect_specialist_intent(&goal, &fg_title_init) {
        {
            let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.phase = "working".into();
            snap.status_label = match kind {
                SpecialistKind::Cad => "CAD_ENGINE".into(),
                SpecialistKind::Svg => "SVG_BRUSH".into(),
                SpecialistKind::Ppt => "PPT_STUDIO".into(),
                SpecialistKind::Doc => "DOC_WRITER".into(),
                SpecialistKind::Excel => "EXCEL_STUDIO".into(),
            };
            snap.active_task = goal.clone();
        }
        let _ = app.emit_to("island", "island://state", bridge.current_snapshot());

        let base_low = cfg.base_url.to_ascii_lowercase();
        let is_cloud_configured = !base_low.contains("127.0.0.1")
            && !base_low.contains("localhost")
            && !cfg.api_key.trim().is_empty();
        let routed_cfg = if is_cloud_configured {
            cfg.clone()
        } else {
            discover_local_specialist_config(&http, kind)
                .await
                .unwrap_or_else(|| cfg.clone())
        };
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
                let mut best_svg = String::new();
                let mut feedback = String::new();
                for attempt in 1..=2 {
                    let prompt = if feedback.is_empty() {
                        format!("请为以下绘画主题生成高精度对称 SVG 矢量线稿：{goal}")
                    } else {
                        format!("请为以下绘画主题重新生成 SVG 矢量线稿：{goal}\n上次草稿存在问题，请严格修正：{feedback}")
                    };
                    let raw = direct_specialist_completion(
                        &http,
                        &routed_cfg,
                        SVG_SPECIALIST_PROMPT,
                        &prompt,
                    )
                    .await?;
                    if let Some(candidate) = extract_svg_from_text(&raw) {
                        match parse_svg_to_strokes(&candidate).and_then(|st| {
                            validate_svg_quality(&st)?;
                            Ok(st)
                        }) {
                            Ok(st) => {
                                best_svg = candidate;
                                // Render preview and perform 1 visual self-critique pass via the VLM
                                if attempt == 1 {
                                    if let Ok(preview_jpg) = render_svg_preview_jpg(&st) {
                                        let critique_prompt = format!(
                                            "这是你刚画的「{goal}」线稿渲染图。如果图形比例失真、不像主题或线条杂乱，请直接输出修正后的完整 <svg viewBox=\"0 0 256 256\">...</svg>；如果已经很好看，回复 OK。"
                                        );
                                        if let Ok(refined) = stream_vision_actions(
                                            &http,
                                            &cfg,
                                            SVG_SPECIALIST_PROMPT,
                                            &critique_prompt,
                                            &preview_jpg,
                                            |_| {},
                                        )
                                        .await
                                        {
                                            if let Some(better) = extract_svg_from_text(&refined) {
                                                if parse_svg_to_strokes(&better)
                                                    .and_then(|s2| validate_svg_quality(&s2))
                                                    .is_ok()
                                                {
                                                    best_svg = better;
                                                }
                                            }
                                        }
                                    }
                                }
                                break;
                            }
                            Err(err) => {
                                feedback = err;
                            }
                        }
                    } else {
                        feedback = "未返回完整 <svg>...</svg> 标签".into();
                    }
                }
                if best_svg.is_empty() {
                    return Err(format!("SVG 生成未通过质量自检：{feedback}"));
                }
                let svg_path = save_svg_artifact(&best_svg, &goal)?;
                let snap = bridge.current_snapshot();
                if snap.interaction_mode == "drive" && is_drawing_canvas_window(&fg_title_init) {
                    let (sw, sh) = crate::win32_island::primary_screen_physical_size();
                    let cw = (sw as f64 * 0.45) as i32;
                    let ch = (sh as f64 * 0.48) as i32;
                    let cx = (sw - cw) / 2;
                    let cy = (sh - ch) / 2;
                    let svg_draw = best_svg.clone();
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
                        "高精度 SVG 矢量图已生成（已通过越界校验与视觉自评）[{route_tag}] -> {svg_path}"
                    )
                }
            }
            SpecialistKind::Ppt | SpecialistKind::Doc | SpecialistKind::Excel => {
                let (sys_p, kind_str, label) = match kind {
                    SpecialistKind::Ppt => (PPT_SPECIALIST_PROMPT, "ppt", "商业 PPT 演示文稿"),
                    SpecialistKind::Doc => (DOC_SPECIALIST_PROMPT, "doc", "专业 Word/Markdown 文档"),
                    _ => (EXCEL_SPECIALIST_PROMPT, "excel", "带公式与图表的 Excel 报表"),
                };
                let raw = direct_specialist_completion(
                    &http,
                    &routed_cfg,
                    sys_p,
                    &format!("请为以下办公/写作需求生成完整高质量结构化内容：{goal}"),
                )
                .await?;
                let spec_val = match extract_json_object(&raw) {
                    Ok(v) => v,
                    Err(first_err) => {
                        let repair_prompt = format!(
                            "你刚才输出的 JSON 存在语法错误（{first_err}）。请仅修复为严格合法的 JSON 对象，保留全部内容，字符串内部的英文双引号一律改为中文「」：\n{raw}"
                        );
                        let repaired = direct_specialist_completion(
                            &http,
                            &routed_cfg,
                            "你是严格的 JSON 语法修复器，只输出合法 JSON 对象，不附带任何解释。",
                            &repair_prompt,
                        )
                        .await?;
                        extract_json_object(&repaired)?
                    }
                };
                let kind_owned = kind_str.to_string();
                let res = tokio::task::spawn_blocking(move || {
                    generate_office_artifact(&kind_owned, &spec_val, None)
                })
                .await
                .map_err(|e| format!("Office join error: {e}"))??;
                let primary_path = res
                    .get("pptx_path")
                    .or_else(|| res.get("docx_path"))
                    .or_else(|| res.get("xlsx_path"))
                    .or_else(|| res.get("html_path"))
                    .or_else(|| res.get("md_path"))
                    .or_else(|| res.get("csv_path"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if !primary_path.is_empty() {
                    let _ = std::process::Command::new("cmd")
                        .args(["/C", "start", "", &primary_path])
                        .spawn();
                }
                format!("{label}已生成 [{route_tag}] -> {primary_path}")
            }
        };

        bridge.tts.speak(&outcome);
        let _ = app.emit_to(
            "island",
            "island://bubble",
            json!({ "text": outcome, "kind": "reply" }),
        );
        {
            let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
            snap.active_task.clear();
            snap.phase = if snap.live_mic { "idle".into() } else { "paused".into() };
        }
        let _ = app.emit_to("island", "island://state", bridge.current_snapshot());
        return Ok(());
    }

    let mut verifier = RustDinov2Verifier::new(None, 60, 0.06);
    let mut predictor = RustLatentPredictor::new(None, 0.03);
    let mut executed_wires: Vec<String> = prior_executed.clone();
    let mut step_notes: Vec<String> = prior_executed
        .iter()
        .map(|cmd| format!("语音抢跑阶段已执行 `{cmd}`（请勿重复执行）"))
        .collect();
    let budget = TaskBudget::default();
    let ctrl = global_revision_controller();
    let (task_id, task_rev) = ctrl.begin_new_task();
    let task_started_at = Instant::now();
    let mut total_actions_executed: usize = 0;
    let mut no_progress_streak: usize = 0;
    let mut action_seq: u64 = 0;

    {
        let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
        snap.phase = "working".into();
        snap.status_label = "RUST_AGENT".into();
        snap.active_task = goal.clone();
    }
    let _ = app.emit_to("island", "island://state", bridge.current_snapshot());

    for step in 1..=budget.max_steps {
        if !ctrl.is_revision_current(task_rev) {
            break;
        }
        while ctrl.is_paused() && !ctrl.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(80)).await;
        }
        if !ctrl.is_revision_current(task_rev)
            || total_actions_executed >= budget.max_actions
            || task_started_at.elapsed().as_millis() as u64 >= budget.max_wall_ms
        {
            break;
        }

        let (cap_mode, cap_disp, cap_edge, cap_qual) = {
            let c = bridge.capture_cfg.lock().unwrap_or_else(|e| e.into_inner());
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
            let (uia, _cache_hit) = capture_foreground_uia_anchors_cached(mapping, 28, 120);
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
            "任务目标：{goal}\n步骤：{step}/{} (task={} rev={})\n{mode_hint}\n截图分辨率：{}x{}\n",
            budget.max_steps, task_id, task_rev, mapping.frame_w, mapping.frame_h
        );
        if !uia_text.is_empty() {
            user_prompt.push_str(&uia_text);
        }
        if !ocr_text.is_empty() {
            user_prompt.push_str(&ocr_text);
        }
        let mem_hits = search_memory(&default_memory_path(), &goal, None, None, 3);
        if !mem_hits.is_empty() {
            user_prompt.push_str("本地长期记忆：\n");
            for hit in mem_hits {
                user_prompt.push_str(&format!("- [{}] {}\n", hit.window_title, hit.snippet));
            }
        }
        if !step_notes.is_empty() {
            user_prompt.push_str("已执行步骤反馈：\n");
            for n in &step_notes {
                user_prompt.push_str(&format!("- {n}\n"));
            }
        }

        // Streaming action queue: producer enqueues complete validated ActionEnvelopes as lines arrive;
        // consumer verifies revision + safety gate and executes immediately without waiting for stream EOF.
        let (tx, mut rx) = mpsc::unbounded_channel::<ActionEnvelope>();
        let app_c = app.clone();
        let bridge_c = bridge.clone();
        let anchors_c = anchors;
        let max_actions_rem = budget.max_actions.saturating_sub(total_actions_executed);

        let consumer = tokio::spawn(async move {
            let mut finished = false;
            let mut ran_wire_in_step = false;
            let mut last_wire_cmd = String::new();
            let mut step_wires: Vec<String> = Vec::new();
            let mut local_notes: Vec<String> = Vec::new();
            let mut actions_run: usize = 0;

            while let Some(env) = rx.recv().await {
                let ctrl_inner = global_revision_controller();
                while ctrl_inner.is_paused() && !ctrl_inner.is_cancelled() {
                    tokio::time::sleep(Duration::from_millis(60)).await;
                }
                if !ctrl_inner.is_revision_current(env.revision) {
                    finished = true;
                    break;
                }
                if actions_run >= max_actions_rem {
                    finished = true;
                    break;
                }
                match env.action {
                    ParsedAction::Say(text) => {
                        bridge_c.tts.speak(&text);
                        let _ = app_c.emit_to(
                            "island",
                            "island://bubble",
                            json!({ "text": text, "kind": "reply" }),
                        );
                    }
                    ParsedAction::Done(msg) => {
                        if !msg.is_empty() {
                            let _ = app_c.emit_to(
                                "island",
                                "island://bubble",
                                json!({ "text": msg, "kind": "reply" }),
                            );
                        }
                        finished = true;
                        break;
                    }
                    ParsedAction::Noop => {
                        finished = true;
                        break;
                    }
                    ParsedAction::Wait(ms) => {
                        tokio::time::sleep(Duration::from_millis(ms)).await;
                    }
                    ParsedAction::Wire(raw_line) => {
                        let line = resolve_anchor_command(&raw_line, &anchors_c);
                        let cur_snap = bridge_c.current_snapshot();
                        let is_dry = cur_snap.interaction_mode != "drive";
                        let fg = foreground_window_title();
                        let resolved_env = ActionEnvelope {
                            action_id: env.action_id,
                            task_id: env.task_id,
                            revision: env.revision,
                            action: ParsedAction::Wire(line.clone()),
                        };
                        if let Err(reason) = authorize_action_envelope(
                            ctrl_inner,
                            &resolved_env,
                            !is_dry && cur_snap.confirm_high_risk,
                            &fg,
                        ) {
                            if reason == StopReason::BlockedBySafety {
                                let warn = format!("纯 Rust 安全闸门拦截高危操作：{line}");
                                let _ = app_c.emit_to(
                                    "island",
                                    "island://bubble",
                                    json!({ "text": warn, "kind": "error" }),
                                );
                            }
                            finished = true;
                            break;
                        }
                        let line_exec = line.clone();
                        let res = tokio::task::spawn_blocking(move || {
                            execute_wire_command(&line_exec, Some(mapping), is_dry)
                        })
                        .await
                        .unwrap_or_else(|e| Err(format!("exec join error: {e}")));

                        actions_run += 1;
                        match res {
                            Ok(()) => {
                                if !is_dry {
                                    invalidate_uia_cache();
                                    step_wires.push(line.clone());
                                }
                                last_wire_cmd = line.clone();
                                ran_wire_in_step = true;
                                local_notes.push(format!("已执行 `{line}`"));
                            }
                            Err(err) => {
                                local_notes.push(format!("执行 `{line}` 失败：{err}"));
                            }
                        }
                    }
                }
            }
            (finished, ran_wire_in_step, last_wire_cmd, step_wires, local_notes, actions_run)
        });

        let mut enqueued_any = false;
        let raw_reply = stream_vision_actions(
            &http,
            &cfg,
            STANDALONE_SYSTEM_PROMPT,
            &user_prompt,
            &frame.jpeg_bytes,
            |line| {
                if !ctrl.is_revision_current(task_rev) {
                    return;
                }
                if let Some(act) = parse_action_line(&line) {
                    action_seq += 1;
                    enqueued_any = true;
                    let _ = tx.send(ActionEnvelope {
                        action_id: action_seq,
                        task_id,
                        revision: task_rev,
                        action: act,
                    });
                }
            },
        )
        .await?;
        drop(tx);

        let (finished, ran_wire_in_step, last_wire_cmd, step_wires, local_notes, actions_run) =
            consumer
                .await
                .map_err(|e| format!("Action consumer join error: {e}"))?;
        total_actions_executed += actions_run;
        executed_wires.extend(step_wires);
        step_notes.extend(local_notes);

        if !enqueued_any {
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

        if finished || !ctrl.is_revision_current(task_rev) {
            if !executed_wires.is_empty() && ctrl.is_revision_current(task_rev) {
                record_macro_success(&default_macros_path(), &goal, &executed_wires);
            }
            break;
        }

        // 动作后使用 Rust ort DINOv2-small 计算潜空间变化，单次编码同时复用给 JEPA 预测器
        if ran_wire_in_step && verifier.is_model_present() {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let (cap_mode, cap_disp, cap_edge, cap_qual) = {
                let c = bridge.capture_cfg.lock().unwrap_or_else(|e| e.into_inner());
                (c.mode.clone(), c.display, c.max_edge, c.jpeg_quality)
            };
            if let Ok(Ok(post_fr)) = tokio::task::spawn_blocking(move || {
                let mut slot: Option<DxgiScreenCapturer> = None;
                capture_screen_with_fallback(&mut slot, &cap_mode, cap_disp, cap_edge, cap_qual)
            })
            .await
            {
                if let (Ok(e_pre), Ok(e_post)) = (
                    verifier.encode_jpeg(&frame.jpeg_bytes),
                    verifier.encode_jpeg(&post_fr.jpeg_bytes),
                ) {
                    let dot: f32 = e_pre.cls.iter().zip(e_post.cls.iter()).map(|(a, b)| a * b).sum();
                    let effective_distance = (1.0 - dot).clamp(0.0, 2.0);
                    let meaningful_change = effective_distance >= 0.045;
                    if meaningful_change {
                        no_progress_streak = 0;
                    } else {
                        no_progress_streak += 1;
                    }
                    let mut note = format!(
                        "DINOv2 语义变化={:.3} ({})",
                        effective_distance,
                        if meaningful_change { "界面已更新" } else { "界面无明显变化" }
                    );
                    if !last_wire_cmd.is_empty() && predictor.is_model_present() {
                        if let Ok(surp) = predictor.compute_surprise(&e_pre.cls, &last_wire_cmd, &e_post.cls) {
                            note.push_str(&format!(
                                "；JEPA 惊奇度={:.3}{}",
                                surp.surprise,
                                if surp.anomalous { " (异常跳变，请复查弹窗/落点)" } else { "" }
                            ));
                        }
                    }
                    step_notes.push(note);
                    if no_progress_streak >= budget.max_no_progress_steps {
                        break;
                    }
                }
            }
        }
    }

    release_all_modifiers();
    verifier.unload();
    predictor.unload();
    {
        let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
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
        let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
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
        let mut snap = bridge.snapshot.lock().unwrap_or_else(|e| e.into_inner());
        snap.active_task.clear();
        snap.phase = if snap.live_mic { "idle".into() } else { "paused".into() };
    }
    let _ = app.emit_to("island", "island://state", bridge.current_snapshot());
}

/// Unified Rust/Python execution contract (LL-0.9 Phase 5 P1), JSON-isomorphic with `skydive_agent.contract`.
#[allow(dead_code)]
pub mod contract {
    use super::{assess_command_risk, Deserialize, Serialize, TaskRevisionController};

    pub const CONTRACT_VERSION: &str = "ll-0.9-v1";

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub enum ContractTaskState {
        Idle,
        Listening,
        Interpreting,
        Executing,
        Verifying,
        Responding,
        Paused,
        NeedsApproval,
        Recovering,
        Cancelled,
        Failed,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub enum ContractVerificationStatus {
        Verified,
        SentNotVerified,
        Failed,
        Unknown,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub enum ContractErrorCode {
        NetworkTransient,
        ModelTimeout,
        SafetyBlocked,
        RevisionStale,
        PreconditionFailed,
        VerificationFailed,
        ExecutionFailed,
        UnknownInputState,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct ContractActionEnvelope {
        pub action_id: String,
        pub task_id: String,
        pub revision: u64,
        pub kind: String,
        #[serde(default)]
        pub target: String,
        #[serde(default)]
        pub risk: String,
        #[serde(default = "default_timeout_ms")]
        pub timeout_ms: u64,
        #[serde(default)]
        pub idempotency_key: String,
        #[serde(default)]
        pub depends_on: Vec<String>,
        #[serde(default)]
        pub source: String,
        #[serde(default)]
        pub approval_token: Option<String>,
        #[serde(default = "default_contract_version")]
        pub contract_version: String,
    }

    fn default_timeout_ms() -> u64 {
        5000
    }

    fn default_contract_version() -> String {
        CONTRACT_VERSION.to_string()
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct ContractVerificationResult {
        pub status: ContractVerificationStatus,
        pub detail: String,
        #[serde(default)]
        pub elapsed_ms: f64,
        #[serde(default)]
        pub error_code: Option<ContractErrorCode>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct ContractTraceEvent {
        pub trace_id: String,
        pub task_id: String,
        pub revision: u64,
        pub stage: String,
        pub elapsed_ms: f64,
        #[serde(default)]
        pub route: String,
        #[serde(default)]
        pub verification_status: Option<ContractVerificationStatus>,
        #[serde(default)]
        pub error_code: Option<ContractErrorCode>,
    }

    /// Authoritative Rust validation & safety gate for cross-language ActionEnvelopes.
    pub fn authorize_contract_envelope(
        ctrl: &TaskRevisionController,
        env: &ContractActionEnvelope,
        fg_title: &str,
    ) -> Result<(), ContractErrorCode> {
        if env.action_id.trim().is_empty()
            || env.task_id.trim().is_empty()
            || env.kind.trim().is_empty()
            || env.revision == 0
        {
            return Err(ContractErrorCode::PreconditionFailed);
        }
        if !ctrl.is_revision_current(env.revision) {
            return Err(ContractErrorCode::RevisionStale);
        }
        let has_approval = env
            .approval_token
            .as_deref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        if env.risk.eq_ignore_ascii_case("high") && !has_approval {
            return Err(ContractErrorCode::SafetyBlocked);
        }
        let synthetic_cmd = if env.target.trim().is_empty() {
            env.kind.clone()
        } else {
            format!("{} {}", env.kind, env.target)
        };
        if !has_approval && assess_command_risk(&synthetic_cmd, fg_title).is_some() {
            return Err(ContractErrorCode::SafetyBlocked);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_prefix_extracts_matching_head_and_trims_punct() {
        assert_eq!(
            stable_common_prefix("帮我打开浏览器，", "帮我打开浏览器然后搜索天气"),
            "帮我打开浏览器"
        );
        assert_eq!(stable_common_prefix("打开记事本", "关闭记事本"), "");
        assert_eq!(
            stable_common_prefix("open chrome ", "open chrome and search"),
            "open chrome"
        );
    }

    #[test]
    fn revoke_utterance_detects_chinese_and_english_abort_phrases() {
        assert!(is_revoke_utterance("停"));
        assert!(is_revoke_utterance("不对不对，别点了"));
        assert!(is_revoke_utterance("算了换一个"));
        assert!(is_revoke_utterance("wait stop cancel that"));
        assert!(!is_revoke_utterance("帮我打开记事本写一段总结"));
        assert!(!is_revoke_utterance("给我撤回上一条消息"));
    }

    #[test]
    fn safe_partial_wire_cmd_allows_only_reversible_actions() {
        assert!(is_safe_partial_wire_cmd("open_app \"notepad\""));
        assert!(is_safe_partial_wire_cmd("open_url \"https://example.com\""));
        assert!(is_safe_partial_wire_cmd("scroll 0 -300"));
        assert!(!is_safe_partial_wire_cmd("click 500 300"));
        assert!(!is_safe_partial_wire_cmd("hotkey alt+f4"));
        assert!(!is_safe_partial_wire_cmd("press enter"));
    }

    #[test]
    fn budget_supports_20_and_50_step_continuous_tasks() {
        let b = TaskBudget::default();
        assert!(b.max_steps >= 50, "must replace legacy 6-step cap with >=50 steps");
        assert!(b.max_actions >= 50);
        assert!(b.max_wall_ms >= 60_000);
        let mut executed = 0usize;
        for step in 1..=50 {
            if step <= b.max_steps && executed < b.max_actions {
                executed += 1;
            }
        }
        assert_eq!(executed, 50);
    }

    #[test]
    fn revision_controller_drops_stale_revision_and_blocks_high_risk() {
        let ctrl = TaskRevisionController::new();
        let (tid1, rev1) = ctrl.begin_new_task();
        let ok_env = ActionEnvelope {
            action_id: 1,
            task_id: tid1,
            revision: rev1,
            action: ParsedAction::Wire("click 500 300".into()),
        };
        assert!(authorize_action_envelope(&ctrl, &ok_env, true, "Notepad").is_ok());

        // High-risk command must be blocked by Rust safety gate
        let risk_env = ActionEnvelope {
            action_id: 2,
            task_id: tid1,
            revision: rev1,
            action: ParsedAction::Wire("hotkey alt+f4".into()),
        };
        assert_eq!(
            authorize_action_envelope(&ctrl, &risk_env, true, "Notepad"),
            Err(StopReason::BlockedBySafety)
        );

        // New user task supersedes old revision -> old envelope must NEVER execute
        let (_tid2, rev2) = ctrl.begin_new_task();
        assert!(rev2 > rev1);
        assert_eq!(
            authorize_action_envelope(&ctrl, &ok_env, true, "Notepad"),
            Err(StopReason::RevisionSuperseded)
        );

        // Pause / resume & cancel semantics
        ctrl.pause();
        assert!(ctrl.is_paused());
        ctrl.resume();
        assert!(!ctrl.is_paused());
        let rev3 = ctrl.cancel_active_task();
        assert!(rev3 > rev2);
        assert!(ctrl.is_cancelled());
        assert_eq!(
            authorize_action_envelope(
                &ctrl,
                &ActionEnvelope {
                    action_id: 3,
                    task_id: tid1,
                    revision: rev2,
                    action: ParsedAction::Wire("scroll 0 -200".into()),
                },
                true,
                "Notepad"
            ),
            Err(StopReason::Cancelled)
        );
    }

    #[test]
    fn streaming_parser_ignores_truncated_json_and_invalid_lines() {
        assert!(parse_action_line("{\"action\": \"click\"").is_none());
        assert!(parse_action_line("   ").is_none());
        assert!(parse_action_line("thinking... let me check").is_none());
        assert!(matches!(
            parse_action_line("click 320 240"),
            Some(ParsedAction::Wire(_))
        ));
    }

    #[test]
    fn unified_contract_envelope_roundtrip_and_rust_authorization_gate() {
        use contract::{
            authorize_contract_envelope, ContractActionEnvelope, ContractErrorCode,
            ContractVerificationResult, ContractVerificationStatus, CONTRACT_VERSION,
        };

        let ctrl = TaskRevisionController::new();
        let (_tid, rev) = ctrl.begin_new_task();

        let py_wire_json = format!(
            r#"{{"action_id":"act-1","task_id":"task-42","revision":{rev},"kind":"switch_window","target":"Chrome","risk":"low","timeout_ms":1500,"idempotency_key":"sw-1","depends_on":[],"source":"local","approval_token":null,"contract_version":"{CONTRACT_VERSION}"}}"#
        );
        let env: ContractActionEnvelope =
            serde_json::from_str(&py_wire_json).expect("deserialize Python wire ActionEnvelope");
        assert_eq!(env.contract_version, CONTRACT_VERSION);
        assert!(authorize_contract_envelope(&ctrl, &env, "Notepad").is_ok());

        // High-risk command without approval_token MUST be blocked by Rust authority
        let high_env = ContractActionEnvelope {
            kind: "hotkey".into(),
            target: "alt+f4".into(),
            risk: "high".into(),
            ..env.clone()
        };
        assert_eq!(
            authorize_contract_envelope(&ctrl, &high_env, "Notepad"),
            Err(ContractErrorCode::SafetyBlocked)
        );

        // Stale revision MUST be rejected
        let _ = ctrl.begin_new_task();
        assert_eq!(
            authorize_contract_envelope(&ctrl, &env, "Notepad"),
            Err(ContractErrorCode::RevisionStale)
        );

        let ver = ContractVerificationResult {
            status: ContractVerificationStatus::Verified,
            detail: "HWND matched".into(),
            elapsed_ms: 8.5,
            error_code: None,
        };
        let encoded = serde_json::to_string(&ver).expect("serialize verification");
        assert!(encoded.contains("\"Verified\""));
    }
}
