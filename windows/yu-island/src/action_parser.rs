#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedAction {
    Say(String),
    Done(String),
    Noop,
    Wait(u64),
    Wire(String),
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

pub fn parse_action_line(raw: &str) -> Option<ParsedAction> {
    let line = raw.trim();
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
    use super::{parse_action_line, ParsedAction};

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
}
