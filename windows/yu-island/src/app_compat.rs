//! R6: Windows application compatibility & IME-safe routing layer.
//! Classifies foreground Windows apps (Electron/Chromium, WeChat/IM, WPS/Office, CAD/Canvas,
//! Terminals, Local Scratch Editors) to prevent IME hotkey corruption, unsafe draft streaming,
//! and multi-monitor DPI coordinate drift.

#![allow(dead_code)]

use crate::draft_stream::DraftSurfaceKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppCompatClass {
    LocalScratchEditor,
    ChatOrIm,
    Terminal,
    BrowserOrElectron,
    OfficeOrWps,
    CadOrCanvas,
    PasswordOrAuth,
    StandardWin32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppCompatProfile {
    pub class: AppCompatClass,
    pub draft_surface: DraftSurfaceKind,
    /// Prefer clipboard paste (`CF_UNICODETEXT` + `Ctrl+V`) over per-key Unicode SendInput
    /// to avoid Chinese IME (Microsoft Pinyin / Sogou / WeChat IME) interception.
    pub prefer_clipboard_for_cjk: bool,
    /// Whether this app commonly requires OCR/SoM fallback alongside UIA.
    pub needs_visual_fallback: bool,
}

/// Classify a Windows foreground window by process name and window title.
pub fn classify_app_compat(process_name: &str, window_title: &str) -> AppCompatProfile {
    let proc_low = process_name.trim().to_ascii_lowercase();
    let title_low = window_title.trim().to_ascii_lowercase();

    if ["password", "密码", "登录", "sign in", "credential", "uac", "1password", "bitwarden", "keepass"]
        .iter()
        .any(|kw| title_low.contains(kw) || proc_low.contains(kw))
    {
        return AppCompatProfile {
            class: AppCompatClass::PasswordOrAuth,
            draft_surface: DraftSurfaceKind::SecretOrPassword,
            prefer_clipboard_for_cjk: false,
            needs_visual_fallback: false,
        };
    }

    if ["cmd.exe", "powershell", "pwsh", "windowsterminal", "wt.exe", "wezterm", "alacritty", "mintty"]
        .iter()
        .any(|kw| proc_low.contains(kw) || title_low.contains("powershell") || title_low.contains("命令提示符"))
    {
        return AppCompatProfile {
            class: AppCompatClass::Terminal,
            draft_surface: DraftSurfaceKind::Terminal,
            prefer_clipboard_for_cjk: true,
            needs_visual_fallback: false,
        };
    }

    if ["wechat", "weixin", "qq.exe", "tim.exe", "dingtalk", "feishu", "lark", "slack", "discord", "telegram"]
        .iter()
        .any(|kw| proc_low.contains(kw) || title_low.contains("微信") || title_low.contains("钉钉") || title_low.contains("飞书"))
    {
        return AppCompatProfile {
            class: AppCompatClass::ChatOrIm,
            draft_surface: DraftSurfaceKind::ChatComposer,
            prefer_clipboard_for_cjk: true,
            needs_visual_fallback: true,
        };
    }

    if ["notepad", "notepad++", "sublime", "typora", "obsidian", "code.exe", "cursor.exe"]
        .iter()
        .any(|kw| proc_low.contains(kw) || title_low.contains("记事本"))
    {
        return AppCompatProfile {
            class: AppCompatClass::LocalScratchEditor,
            draft_surface: DraftSurfaceKind::LocalScratchEditor,
            prefer_clipboard_for_cjk: true,
            needs_visual_fallback: false,
        };
    }

    if ["acad.exe", "mspaint", "photoshop", "krita", "figma", "blender", "sketchup", "solidworks"]
        .iter()
        .any(|kw| proc_low.contains(kw) || title_low.contains("画图") || title_low.contains("autocad"))
    {
        return AppCompatProfile {
            class: AppCompatClass::CadOrCanvas,
            draft_surface: DraftSurfaceKind::AutosaveForm,
            prefer_clipboard_for_cjk: true,
            needs_visual_fallback: true,
        };
    }

    if ["wps", "winword", "excel", "powerpnt"]
        .iter()
        .any(|kw| proc_low.contains(kw))
    {
        return AppCompatProfile {
            class: AppCompatClass::OfficeOrWps,
            draft_surface: DraftSurfaceKind::AutosaveForm,
            prefer_clipboard_for_cjk: true,
            needs_visual_fallback: true,
        };
    }

    if ["chrome.exe", "msedge.exe", "firefox.exe", "electron"]
        .iter()
        .any(|kw| proc_low.contains(kw))
    {
        return AppCompatProfile {
            class: AppCompatClass::BrowserOrElectron,
            draft_surface: DraftSurfaceKind::LiveSearch,
            prefer_clipboard_for_cjk: true,
            needs_visual_fallback: true,
        };
    }

    AppCompatProfile {
        class: AppCompatClass::StandardWin32,
        draft_surface: DraftSurfaceKind::AutosaveForm,
        prefer_clipboard_for_cjk: true,
        needs_visual_fallback: false,
    }
}

/// Convert logical DIP coordinates into clamped physical desktop pixels under mixed-DPI scaling.
pub fn logical_to_physical_clamped(
    logical_x: f64,
    logical_y: f64,
    dpi_scale: f64,
    bounds: (i32, i32, i32, i32),
) -> (i32, i32) {
    let scale = dpi_scale.clamp(0.5, 4.0);
    let (bx, by, bw, bh) = bounds;
    let px = bx + (logical_x * scale).round() as i32;
    let py = by + (logical_y * scale).round() as i32;
    let max_x = bx + bw.max(1) - 1;
    let max_y = by + bh.max(1) - 1;
    (px.clamp(bx, max_x), py.clamp(by, max_y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compat_classifier_routes_scratch_editors_im_terminals_and_passwords_safely() {
        let np = classify_app_compat("notepad.exe", "无标题 - 记事本");
        assert_eq!(np.class, AppCompatClass::LocalScratchEditor);
        assert_eq!(np.draft_surface, DraftSurfaceKind::LocalScratchEditor);

        let wc = classify_app_compat("WeChat.exe", "微信");
        assert_eq!(wc.class, AppCompatClass::ChatOrIm);
        assert_eq!(wc.draft_surface, DraftSurfaceKind::ChatComposer);
        assert!(wc.needs_visual_fallback);

        let term = classify_app_compat("WindowsTerminal.exe", "PowerShell");
        assert_eq!(term.draft_surface, DraftSurfaceKind::Terminal);

        let auth = classify_app_compat("chrome.exe", "Sign in - Password");
        assert_eq!(auth.draft_surface, DraftSurfaceKind::SecretOrPassword);
    }

    #[test]
    fn mixed_dpi_conversion_clamps_to_monitor_bounds() {
        assert_eq!(
            logical_to_physical_clamped(100.0, 200.0, 1.5, (1920, 0, 1920, 1080)),
            (2070, 300)
        );
        assert_eq!(
            logical_to_physical_clamped(5000.0, -50.0, 1.25, (0, 0, 1920, 1080)),
            (1919, 0)
        );
    }
}
