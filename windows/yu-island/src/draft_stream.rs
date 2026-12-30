//! R4: Guarded streaming draft text emitter (ported & hardened from BUADive `draft_stream.rs`, MIT).
//!
//! Strictly limited to verified `LocalScratchEditor` surfaces (refuses chats, autosave forms,
//! terminals, password fields, and live search boxes). Buffers incomplete Unicode grapheme
//! clusters and checks hwnd, editor identity, focus, text length, and `intent_generation`
//! on EVERY chunk so a focus switch or user edit never leaks or duplicates text.

#![allow(dead_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSurfaceKind {
    LocalScratchEditor,
    ChatComposer,
    AutosaveForm,
    Terminal,
    SecretOrPassword,
    LiveSearch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveEditorCheck {
    pub hwnd: isize,
    pub editor_id: String,
    pub has_focus: bool,
    pub intent_generation: u64,
    pub current_text_len_chars: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DraftChunkDecision {
    Emit(String),
    Buffering,
    Halt(DraftStreamHalt),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DraftStreamHalt {
    SurfaceNotAllowed(DraftSurfaceKind),
    FocusChanged,
    WindowOrEditorChanged,
    UserEditedField { expected_chars: usize, actual_chars: usize },
    GenerationInvalidated { expected: u64, got: u64 },
}

pub struct GuardedDraftStreamer {
    surface: DraftSurfaceKind,
    bound_hwnd: isize,
    bound_editor_id: String,
    bound_intent_generation: u64,
    expected_len_chars: usize,
    pending_buf: String,
    halted: bool,
}

impl GuardedDraftStreamer {
    pub fn try_new(
        surface: DraftSurfaceKind,
        bound_hwnd: isize,
        bound_editor_id: impl Into<String>,
        bound_intent_generation: u64,
        initial_len_chars: usize,
    ) -> Result<Self, DraftStreamHalt> {
        if surface != DraftSurfaceKind::LocalScratchEditor {
            return Err(DraftStreamHalt::SurfaceNotAllowed(surface));
        }
        Ok(Self {
            surface,
            bound_hwnd,
            bound_editor_id: bound_editor_id.into(),
            bound_intent_generation,
            expected_len_chars: initial_len_chars,
            pending_buf: String::new(),
            halted: false,
        })
    }

    pub fn is_halted(&self) -> bool {
        self.halted
    }

    pub fn push_chunk(&mut self, chunk: &str, live: &LiveEditorCheck) -> DraftChunkDecision {
        if let Some(halt) = self.check_live(live) {
            self.halted = true;
            self.pending_buf.clear();
            return DraftChunkDecision::Halt(halt);
        }
        if chunk.is_empty() {
            return DraftChunkDecision::Buffering;
        }
        self.pending_buf.push_str(chunk);
        let split_at = safe_grapheme_prefix_split(&self.pending_buf);
        if split_at == 0 {
            return DraftChunkDecision::Buffering;
        }
        let emit: String = self.pending_buf.drain(..split_at).collect();
        self.expected_len_chars += emit.chars().count();
        DraftChunkDecision::Emit(emit)
    }

    pub fn flush(&mut self, live: &LiveEditorCheck) -> DraftChunkDecision {
        if let Some(halt) = self.check_live(live) {
            self.halted = true;
            self.pending_buf.clear();
            return DraftChunkDecision::Halt(halt);
        }
        if self.pending_buf.is_empty() {
            return DraftChunkDecision::Buffering;
        }
        let emit = std::mem::take(&mut self.pending_buf);
        self.expected_len_chars += emit.chars().count();
        DraftChunkDecision::Emit(emit)
    }

    fn check_live(&self, live: &LiveEditorCheck) -> Option<DraftStreamHalt> {
        if self.halted {
            return Some(DraftStreamHalt::FocusChanged);
        }
        if self.surface != DraftSurfaceKind::LocalScratchEditor {
            return Some(DraftStreamHalt::SurfaceNotAllowed(self.surface));
        }
        if live.intent_generation != self.bound_intent_generation {
            return Some(DraftStreamHalt::GenerationInvalidated {
                expected: self.bound_intent_generation,
                got: live.intent_generation,
            });
        }
        if live.hwnd != self.bound_hwnd || live.editor_id != self.bound_editor_id {
            return Some(DraftStreamHalt::WindowOrEditorChanged);
        }
        if !live.has_focus {
            return Some(DraftStreamHalt::FocusChanged);
        }
        if live.current_text_len_chars != self.expected_len_chars {
            return Some(DraftStreamHalt::UserEditedField {
                expected_chars: self.expected_len_chars,
                actual_chars: live.current_text_len_chars,
            });
        }
        None
    }
}

fn is_combining_or_joiner(c: char) -> bool {
    let cp = c as u32;
    c == '\u{200D}'
        || (0x0300..=0x036F).contains(&cp)
        || (0x1AB0..=0x1AFF).contains(&cp)
        || (0x1DC0..=0x1DFF).contains(&cp)
        || (0x20D0..=0x20FF).contains(&cp)
        || (0xFE00..=0xFE0F).contains(&cp)
        || (0xFE20..=0xFE2F).contains(&cp)
        || (0x1F3FB..=0x1F3FF).contains(&cp)
}

fn is_regional_indicator(c: char) -> bool {
    (0x1F1E6..=0x1F1FF).contains(&(c as u32))
}

fn safe_grapheme_prefix_split(s: &str) -> usize {
    let indices: Vec<(usize, char)> = s.char_indices().collect();
    if indices.len() <= 1 {
        return 0;
    }
    let mut cut = indices.len() - 1;
    while cut > 0 {
        let (_, ch) = indices[cut];
        let (_, prev) = indices[cut - 1];
        if is_combining_or_joiner(ch)
            || prev == '\u{200D}'
            || (is_regional_indicator(ch) && is_regional_indicator(prev))
        {
            cut -= 1;
        } else {
            break;
        }
    }
    if cut == 0 {
        0
    } else {
        indices[cut].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_unsafe_surfaces_buffers_graphemes_and_halts_on_edit_or_generation_change() {
        for forbidden in [
            DraftSurfaceKind::ChatComposer,
            DraftSurfaceKind::AutosaveForm,
            DraftSurfaceKind::Terminal,
            DraftSurfaceKind::SecretOrPassword,
            DraftSurfaceKind::LiveSearch,
        ] {
            assert!(GuardedDraftStreamer::try_new(forbidden, 1, "e1", 1, 0).is_err());
        }

        let mut st = GuardedDraftStreamer::try_new(
            DraftSurfaceKind::LocalScratchEditor,
            100,
            "notepad_edit",
            5,
            0,
        )
        .unwrap();
        let mut live = LiveEditorCheck {
            hwnd: 100,
            editor_id: "notepad_edit".into(),
            has_focus: true,
            intent_generation: 5,
            current_text_len_chars: 0,
        };

        assert_eq!(st.push_chunk("cafe", &live), DraftChunkDecision::Emit("caf".into()));
        live.current_text_len_chars = 3;
        assert_eq!(st.push_chunk("\u{0301}!", &live), DraftChunkDecision::Emit("e\u{0301}".into()));
        live.current_text_len_chars = 5;

        // Generation superseded mid-stream -> halts immediately
        live.intent_generation = 6;
        assert_eq!(
            st.flush(&live),
            DraftChunkDecision::Halt(DraftStreamHalt::GenerationInvalidated {
                expected: 5,
                got: 6
            })
        );
        assert!(st.is_halted());
    }
}
