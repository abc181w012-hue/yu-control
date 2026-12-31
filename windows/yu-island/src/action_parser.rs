use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedAction {
    Say(String),
    Done(String),
    Noop,
    Wait(u64),
    Wire(String),
}

#[derive(Debug, Clone, Default)]
pub struct AnchorRegistry {
    coords: HashMap<String, (i32, i32)>,
}

impl AnchorRegistry {
    pub fn from_map(coords: HashMap<String, (i32, i32)>) -> Self {
        Self { coords }
    }

    #[cfg(test)]
    pub fn insert(&mut self, handle: String, xy: (i32, i32)) {
        self.coords.insert(handle.to_ascii_lowercase(), xy);
    }

    pub fn get(&self, handle: &str) -> Option<(i32, i32)> {
        self.coords.get(&handle.to_ascii_lowercase()).copied()
    }

    /// Return up to `limit` nearest UIA/OCR anchors within `radius_px` of `(x, y)`
    /// so the planner can re-decide when MPC flags a likely no-op click (no auto-snap).
    pub fn nearby(&self, x: i32, y: i32, radius_px: i32, limit: usize) -> Vec<(String, i32, i32, i32)> {
        let r2 = i64::from(radius_px.max(1)) * i64::from(radius_px.max(1));
        let mut hits: Vec<(String, i32, i32, i32)> = self
            .coords
            .iter()
            .filter_map(|(h, &(ax, ay))| {
                let dx = i64::from(ax - x);
                let dy = i64::from(ay - y);
                let d2 = dx * dx + dy * dy;
                if d2 <= r2 {
                    Some((h.clone(), ax, ay, (d2 as f64).sqrt().round() as i32))
                } else {
                    None
                }
            })
            .collect();
        hits.sort_by_key(|(_, _, _, d)| *d);
        hits.truncate(limit);
        hits
    }
}

/// Spatial NMS fusion between UIA interactive controls and WinRT OCR text anchors
/// (inspired by Microsoft OmniParser v2 / UFO2 hybrid grounding).
/// Eliminates duplicate handles when OCR text sits inside an existing UIA button.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedUiaItem {
    pub role: String,
    pub name: String,
    pub cx: i32,
    pub cy: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedOcrItem {
    pub text: String,
    pub cx: i32,
    pub cy: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedAnchorReport {
    pub uia: Vec<FusedUiaItem>,
    pub ocr: Vec<FusedOcrItem>,
    pub deduped_ocr_count: usize,
}

pub fn fuse_uia_and_ocr_anchors(
    uia_raw: &[(String, String, i32, i32)],
    ocr_raw: &[(String, i32, i32)],
    radius_px: i32,
) -> FusedAnchorReport {
    let r2 = i64::from(radius_px.max(4)) * i64::from(radius_px.max(4));
    let mut uia: Vec<FusedUiaItem> = uia_raw
        .iter()
        .map(|(role, name, cx, cy)| FusedUiaItem {
            role: role.clone(),
            name: name.clone(),
            cx: *cx,
            cy: *cy,
        })
        .collect();
    let mut ocr: Vec<FusedOcrItem> = Vec::with_capacity(ocr_raw.len());
    let mut deduped = 0usize;

    for (text, ox, oy) in ocr_raw {
        let t_low = text.trim().to_ascii_lowercase();
        let mut merged = false;
        for u in &mut uia {
            let dx = i64::from(*ox - u.cx);
            let dy = i64::from(*oy - u.cy);
            if dx * dx + dy * dy <= r2 {
                let u_low = u.name.trim().to_ascii_lowercase();
                if u_low.is_empty() {
                    u.name = text.trim().to_string();
                    merged = true;
                    break;
                }
                if !t_low.is_empty() && (u_low.contains(&t_low) || t_low.contains(&u_low)) {
                    if text.trim().len() > u.name.trim().len() {
                        u.name = text.trim().to_string();
                    }
                    merged = true;
                    break;
                }
            }
        }
        if merged {
            deduped += 1;
        } else {
            ocr.push(FusedOcrItem {
                text: text.clone(),
                cx: *ox,
                cy: *oy,
            });
        }
    }

    FusedAnchorReport {
        uia,
        ocr,
        deduped_ocr_count: deduped,
    }
}

/// Resolve structured handle commands such as `click @u3` or `double_click @t2` into pixel coordinates.
pub fn resolve_anchor_command(raw: &str, registry: &AnchorRegistry) -> String {
    let trimmed = raw.trim();
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() == 2 && parts[1].starts_with('@') {
        let verb = parts[0].to_ascii_lowercase();
        if matches!(verb.as_str(), "click" | "double_click" | "right_click" | "move") {
            if let Some((x, y)) = registry.get(parts[1]) {
                return format!("{verb} {x} {y}");
            }
        }
    }
    trimmed.to_string()
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\''))) {
        t[1..t.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\n", "\n")
            .to_string()
    } else {
        t.to_string()
    }
}

fn strip_list_and_code_decorations(raw: &str) -> &str {
    let mut s = raw.trim();
    for prefix in ["- ", "* ", "• "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
            break;
        }
    }
    if let Some(dot_pos) = s.find(". ") {
        if dot_pos > 0 && dot_pos <= 3 && s[..dot_pos].chars().all(|c| c.is_ascii_digit()) {
            s = s[dot_pos + 2..].trim();
        }
    }
    if s.len() >= 2 && s.starts_with('`') && s.ends_with('`') {
        s = s[1..s.len() - 1].trim();
    }
    s
}

pub fn parse_action_line(raw: &str) -> Option<ParsedAction> {
    let line = strip_list_and_code_decorations(raw);
    if line.is_empty() || line.starts_with("```") || line.starts_with('#') {
        return None;
    }
    let mut parts = line.splitn(2, char::is_whitespace);
    let verb = parts.next()?.trim().to_ascii_lowercase();
    let rest = parts.next().unwrap_or("").trim();

    match verb.as_str() {
        "say" => {
            let text = unquote(rest);
            if text.is_empty() {
                None
            } else {
                Some(ParsedAction::Say(text))
            }
        }
        "done" => Some(ParsedAction::Done(unquote(rest))),
        "noop" => Some(ParsedAction::Noop),
        "wait" => {
            let ms = rest.parse::<u64>().unwrap_or(500).clamp(50, 3000);
            Some(ParsedAction::Wait(ms))
        }
        "click" | "double_click" | "right_click" | "move" | "drag" | "type" | "press"
        | "hotkey" | "scroll" | "open_app" | "open_url" => Some(ParsedAction::Wire(line.to_string())),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        fuse_uia_and_ocr_anchors, parse_action_line, resolve_anchor_command, AnchorRegistry,
        ParsedAction,
    };

    #[test]
    fn spatial_fusion_dedups_overlapping_ocr_and_enriches_unnamed_uia() {
        let uia = vec![
            ("Button".into(), "Send".into(), 500, 400),
            ("Button".into(), "".into(), 700, 400),
        ];
        let ocr = vec![
            ("Send".into(), 506, 404),
            ("Confirm".into(), 705, 398),
            ("Settings".into(), 120, 80),
        ];
        let fused = fuse_uia_and_ocr_anchors(&uia, &ocr, 28);
        assert_eq!(fused.deduped_ocr_count, 2);
        assert_eq!(fused.uia[0].name, "Send");
        assert_eq!(fused.uia[1].name, "Confirm");
        assert_eq!(fused.ocr.len(), 1);
        assert_eq!(fused.ocr[0].text, "Settings");
    }

    #[test]
    fn parser_handles_say_done_wait_and_wire_actions() {
        assert_eq!(
            parse_action_line(r#"say "已经帮你打开设置""#),
            Some(ParsedAction::Say("已经帮你打开设置".into()))
        );
        assert_eq!(parse_action_line("wait 350"), Some(ParsedAction::Wait(350)));
        assert_eq!(parse_action_line("noop"), Some(ParsedAction::Noop));
        assert_eq!(
            parse_action_line("click 640 360"),
            Some(ParsedAction::Wire("click 640 360".into()))
        );
        assert_eq!(parse_action_line("```text"), None);
    }

    #[test]
    fn anchor_registry_resolves_uia_and_ocr_handles() {
        let mut reg = AnchorRegistry::default();
        reg.insert("@u2".into(), (320, 180));
        reg.insert("@t5".into(), (910, 540));
        assert_eq!(resolve_anchor_command("click @u2", &reg), "click 320 180");
        assert_eq!(
            resolve_anchor_command("double_click @T5", &reg),
            "double_click 910 540"
        );
        assert_eq!(resolve_anchor_command("click 100 200", &reg), "click 100 200");
    }

    #[test]
    fn parser_strips_markdown_bullets_numbering_and_inline_backticks() {
        assert_eq!(
            parse_action_line("- click @u3"),
            Some(ParsedAction::Wire("click @u3".into()))
        );
        assert_eq!(
            parse_action_line("1. `hotkey ctrl+c`"),
            Some(ParsedAction::Wire("hotkey ctrl+c".into()))
        );
        assert_eq!(
            parse_action_line("* say \"你好\""),
            Some(ParsedAction::Say("你好".into()))
        );
    }
}
