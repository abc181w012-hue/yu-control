use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

fn default_office_dir() -> PathBuf {
    let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".yu-control").join("office")
}

fn locate_python_for_office() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from(".venv/Scripts/python.exe"),
        PathBuf::from("../.venv/Scripts/python.exe"),
        PathBuf::from("../../.venv/Scripts/python.exe"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            candidates.push(ancestor.join(".venv").join("Scripts").join("python.exe"));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn slug(raw: &str, fallback: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(32)
        .collect();
    let trimmed = s.trim_matches('_');
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if trimmed.is_empty() {
        format!("{fallback}_{ts}")
    } else {
        format!("{trimmed}_{ts}")
    }
}

/// Dispatch office generation (`ppt`, `doc`, `excel`) to `skydive_agent.office.studio` when Python is available,
/// or fall back cleanly to pure-Rust HTML/Markdown/CSV artifacts with zero Python dependency.
pub fn generate_office_artifact(
    kind: &str,
    spec: &Value,
    out_path: Option<&str>,
) -> Result<Value, String> {
    let norm_kind = kind.trim().to_ascii_lowercase();
    if let Some(py) = locate_python_for_office() {
        let mut cmd = Command::new(&py);
        cmd.args(["-m", "skydive_agent.office.studio", &norm_kind]);
        if let Some(p) = out_path.map(str::trim).filter(|s| !s.is_empty()) {
            cmd.arg(p);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Ok(mut child) = cmd.spawn() {
            if let Some(mut stdin) = child.stdin.take() {
                let payload = serde_json::to_string(spec).unwrap_or_else(|_| "{}".into());
                let _ = stdin.write_all(payload.as_bytes());
            }
            if let Some(output) = child
                .wait_with_output()
                .ok()
                .filter(|o| o.status.success())
            {
                let stdout_str = String::from_utf8_lossy(&output.stdout);
                if let Ok(val) = serde_json::from_str::<Value>(stdout_str.trim()) {
                    return Ok(val);
                }
            }
        }
    }

    // Pure-Rust fallback (zero Python dependency)
    let dir = default_office_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("create office dir failed: {e}"))?;
    let title = spec
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("document");

    match norm_kind.as_str() {
        "ppt" => {
            let path = dir.join(format!("{}.html", slug(title, "deck")));
            let slides = spec
                .get("slides")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let mut body = String::new();
            for (i, s) in slides.iter().enumerate() {
                let st = s.get("title").and_then(Value::as_str).unwrap_or(title);
                body.push_str(&format!("<section><h1>{}</h1>", st));
                if let Some(bullets) = s.get("bullets").and_then(Value::as_array) {
                    body.push_str("<ul>");
                    for b in bullets {
                        if let Some(t) = b.as_str() {
                            body.push_str(&format!("<li>{t}</li>"));
                        }
                    }
                    body.push_str("</ul>");
                }
                body.push_str(&format!("<footer>{:02}</footer></section>", i + 1));
            }
            let html = format!(
                "<!doctype html><meta charset=\"utf-8\"><title>{title}</title><style>body{{margin:0;background:#0b101c;color:#f1f5f9;font-family:'Microsoft YaHei',sans-serif}}section{{min-height:100vh;padding:64px;border-bottom:1px solid #1e293b}}h1{{color:#38bdf8}}</style>{body}"
            );
            fs::write(&path, html).map_err(|e| format!("write html deck failed: {e}"))?;
            Ok(json!({
                "html_path": path.to_string_lossy(),
                "slide_count": slides.len(),
                "mode": "pure_rust_fallback"
            }))
        }
        "doc" => {
            let path = dir.join(format!("{}.md", slug(title, "report")));
            let mut md = format!("# {title}\n\n");
            if let Some(sum) = spec.get("summary").and_then(Value::as_str) {
                md.push_str(&format!("> **核心摘要**：{sum}\n\n"));
            }
            if let Some(secs) = spec.get("sections").and_then(Value::as_array) {
                for sec in secs {
                    if let Some(h) = sec.get("heading").and_then(Value::as_str) {
                        md.push_str(&format!("## {h}\n\n"));
                    }
                    if let Some(ps) = sec.get("paragraphs").and_then(Value::as_array) {
                        for p in ps {
                            if let Some(t) = p.as_str() {
                                md.push_str(&format!("{t}\n\n"));
                            }
                        }
                    }
                }
            }
            fs::write(&path, md).map_err(|e| format!("write md doc failed: {e}"))?;
            Ok(json!({
                "md_path": path.to_string_lossy(),
                "mode": "pure_rust_fallback"
            }))
        }
        "excel" => {
            let path = dir.join(format!("{}.csv", slug(title, "sheet")));
            let mut csv = String::from("\u{FEFF}");
            if let Some(sh) = spec
                .get("sheets")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            {
                if let Some(headers) = sh.get("headers").and_then(Value::as_array) {
                    let row: Vec<String> = headers.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
                    csv.push_str(&row.join(","));
                    csv.push('\n');
                }
                if let Some(rows) = sh.get("rows").and_then(Value::as_array) {
                    for r in rows {
                        if let Some(arr) = r.as_array() {
                            let vals: Vec<String> = arr
                                .iter()
                                .map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))
                                .collect();
                            csv.push_str(&vals.join(","));
                            csv.push('\n');
                        }
                    }
                }
            }
            fs::write(&path, csv).map_err(|e| format!("write csv failed: {e}"))?;
            Ok(json!({
                "csv_path": path.to_string_lossy(),
                "mode": "pure_rust_fallback"
            }))
        }
        _ => Err(format!("Unsupported office artifact kind: {kind}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn office_engine_generates_doc_artifact() {
        let spec = json!({
            "title": "UnitTestReport",
            "summary": "Verify office generation pipeline.",
            "sections": [{
                "heading": "Overview",
                "paragraphs": ["Automated test paragraph."],
                "bullets": ["Point A", "Point B"]
            }]
        });
        let tmp = std::env::temp_dir().join("yu_office_test_doc.docx");
        let res = generate_office_artifact("doc", &spec, Some(&tmp.to_string_lossy())).expect("doc ok");
        assert!(res.get("docx_path").is_some() || res.get("md_path").is_some());
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(tmp.with_extension("md"));
    }
}
