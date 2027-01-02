use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

use image::{codecs::jpeg::JpegEncoder, ColorType, RgbImage};
use serde_json::{json, Value};
use windows::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};

use crate::dxgi_capture::{
    capture_screen_shared, capture_screen_with_fallback, compute_grid_diff, DxgiScreenCapturer,
    GRID_H, GRID_W,
};
use crate::macro_engine::{match_local_macro, record_macro_success};
use crate::memory_store::{append_memory_entry, search_memory};
use crate::ort_engine::{RustDinov2Verifier, RustSenseVoiceAsr, RustSileroVad};
use crate::rust_brain::{parse_direct_uia_intent, resolve_unambiguous_uia_direct_wires};
use crate::session_bridge::{OCR_SNAP_MAX_DIST_PX, STALE_CLICK_MAX_AGE_MS};
use crate::win_uia::{
    capture_foreground_uia_anchors, capture_foreground_uia_anchors_cached, invalidate_uia_cache,
    UiaElementAnchor,
};
use crate::winrt_ocr::{
    extract_som_markers_from_jpeg, find_marker_by_text, snap_point_to_marker, OcrMarker,
};

fn synth_jpeg(bg: [u8; 3], rect: Option<(u32, u32, u32, u32, [u8; 3])>) -> Vec<u8> {
    let mut img = RgbImage::from_fn(256, 256, |_, _| image::Rgb(bg));
    if let Some((x0, y0, x1, y1, col)) = rect {
        for y in y0..y1.min(256) {
            for x in x0..x1.min(256) {
                img.put_pixel(x, y, image::Rgb(col));
            }
        }
    }
    let mut out = Vec::new();
    let mut cur = Cursor::new(&mut out);
    let _ = JpegEncoder::new_with_quality(&mut cur, 85).encode(
        img.as_raw(),
        256,
        256,
        ColorType::Rgb8.into(),
    );
    out
}

pub fn run_cli_benchmark(out_file: Option<&Path>) {
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }

    let mut lines: Vec<String> = vec![
        "# yu-control Native Rust Benchmark Report".to_string(),
        String::new(),
        "| Subsystem | Metric / Latency | Details |".to_string(),
        "| --- | --- | --- |".to_string(),
    ];

    // 1. DXGI Screen Capture: Cold Per-Step D3D11 Init (Legacy) vs Warm Shared Zero-Copy Arc
    let t_cold = Instant::now();
    let mut cold_slot: Option<DxgiScreenCapturer> = None;
    let cold_res = capture_screen_with_fallback(&mut cold_slot, "primary", 0, 1280, 62);
    let cold_cap_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    drop(cold_slot);

    let _ = capture_screen_shared("primary", 0, 1280, 62);
    let t_warm = Instant::now();
    let mut warm_last = None;
    for _ in 0..20 {
        warm_last = capture_screen_shared("primary", 0, 1280, 62).ok();
    }
    let warm_cap_ms = (t_warm.elapsed().as_secs_f64() * 1000.0) / 20.0;

    let (frame_jpg, frame_map) = match (cold_res, warm_last) {
        (_, Some(fr)) => {
            let speedup = cold_cap_ms / warm_cap_ms.max(0.0001);
            lines.push(format!(
                "| Screen Capture ({}) | {:.4} ms (warm) vs {:.2} ms (cold) | {:.0}x faster, {}x{}, JPEG {:.1} KB |",
                fr.backend.to_uppercase(),
                warm_cap_ms,
                cold_cap_ms,
                speedup,
                fr.mapping.frame_w,
                fr.mapping.frame_h,
                fr.jpeg_bytes.len() as f64 / 1024.0
            ));
            (fr.jpeg_bytes.clone(), fr.mapping)
        }
        (Ok(fr), None) => (fr.jpeg_bytes, fr.mapping),
        (Err(e), None) => {
            lines.push(format!("| Screen Capture | ERR | {e} |"));
            return;
        }
    };

    // 2. Native Rust UIA BuildCache Batch IPC & Metadata Cache Probe
    invalidate_uia_cache();
    let t_uia = Instant::now();
    let uia = capture_foreground_uia_anchors(frame_map, 48, 120);
    let uia_ms = t_uia.elapsed().as_secs_f64() * 1000.0;
    let _ = capture_foreground_uia_anchors_cached(frame_map, 48, 120);
    let t_uia_cached = Instant::now();
    for _ in 0..20 {
        let _ = capture_foreground_uia_anchors_cached(frame_map, 48, 120);
    }
    let uia_cached_ms = (t_uia_cached.elapsed().as_secs_f64() * 1000.0) / 20.0;
    lines.push(format!(
        "| Rust UIA BuildCache Batch IPC | {:.2} ms (fresh) / {:.3} ms (cached) | {} controls extracted via single-pass BuildCache |",
        uia_ms,
        uia_cached_ms,
        uia.len()
    ));

    // 2b. UIA Semantic Zero-VLM Direct Dispatch Resolution
    let synth_anchors: Vec<UiaElementAnchor> = (1..=64)
        .map(|i| UiaElementAnchor {
            id: i,
            role: if i == 37 { "Button" } else { "ListItem" },
            name: if i == 37 {
                "保存(&S)".into()
            } else {
                format!("项目条目 {i}")
            },
            cx: (i as i32) * 18,
            cy: 320,
        })
        .collect();
    let t_direct = Instant::now();
    let mut direct_ok = false;
    for _ in 0..200 {
        if let Some(intent) = parse_direct_uia_intent("好的，点击“保存”按钮") {
            direct_ok = resolve_unambiguous_uia_direct_wires(&intent, &synth_anchors).is_some();
        }
    }
    let direct_ms = (t_direct.elapsed().as_secs_f64() * 1000.0) / 200.0;
    lines.push(format!(
        "| UIA Semantic Zero-VLM Direct Engine | {:.4} ms (+ UIA = {:.2} ms E2E) | {:.0}x faster than ~800ms cloud VLM, matched={} |",
        direct_ms,
        direct_ms + uia_ms,
        800.0 / (direct_ms + uia_ms).max(0.1),
        direct_ok
    ));

    // 3. Native Windows WinRT OCR SoM
    let t_ocr = Instant::now();
    let ocr = extract_som_markers_from_jpeg(&frame_jpg, 48);
    let ocr_ms = t_ocr.elapsed().as_secs_f64() * 1000.0;
    lines.push(format!(
        "| Windows WinRT OCR SoM | {:.2} ms | {} text anchors extracted (0 VRAM) |",
        ocr_ms,
        ocr.len()
    ));

    // 4. Rust ort v2 DINOv2-small ONNX (CPU 0 VRAM)
    let mut verifier = RustDinov2Verifier::new(None, 60, 0.06);
    if verifier.is_model_present() {
        let img_a = synth_jpeg([28, 32, 40], None);
        let img_b = synth_jpeg([28, 32, 40], Some((190, 190, 232, 232, [240, 90, 60])));
        let _ = verifier.encode_jpeg(&img_a);
        let t_enc = Instant::now();
        let _ = verifier.encode_jpeg(&img_a);
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        let d_far = verifier
            .compare_frames(&img_a, &img_b, Some((0.1, 0.1)))
            .ok();
        let d_hit = verifier
            .compare_frames(&img_a, &img_b, Some((0.82, 0.82)))
            .ok();
        let contrast = match (d_far, d_hit) {
            (Some(f), Some(h)) => format!(
                "local far={:.3} vs hit={:.3} ({:.1}x contrast), 0 VRAM",
                f.local_distance.unwrap_or(0.0),
                h.local_distance.unwrap_or(0.0),
                h.local_distance.unwrap_or(0.0) / f.local_distance.unwrap_or(0.01).max(0.001)
            ),
            _ => "0 VRAM".to_string(),
        };
        lines.push(format!(
            "| Rust ort DINOv2-small ONNX | {:.2} ms / frame | {} |",
            enc_ms, contrast
        ));
        verifier.unload();
    } else {
        lines.push("| Rust ort DINOv2-small ONNX | N/A | dinov2_small.onnx not installed |".to_string());
    }

    // 5. Rust ort v2 Silero VAD ONNX (512 samples @ 16kHz = 32ms frame)
    let mut vad = RustSileroVad::new(None, 0.45);
    let silence = vec![0i16; 512];
    let _ = vad.speech_probability(&silence);
    let t_vad = Instant::now();
    for _ in 0..20 {
        let _ = vad.speech_probability(&silence);
    }
    let vad_ms = (t_vad.elapsed().as_secs_f64() * 1000.0) / 20.0;
    lines.push(format!(
        "| Rust ort Silero VAD ONNX | {:.2} ms / 32ms chunk | 0 VRAM, stateful [2,1,128] |",
        vad_ms
    ));

    // 6. Rust ort v2 SenseVoice int8 ONNX (1.0s audio @ 16kHz)
    let mut asr = RustSenseVoiceAsr::new(None, None);
    if asr.is_ready() {
        let pcm = vec![0i16; 16000];
        let _ = asr.transcribe_pcm16(&pcm);
        let t_asr = Instant::now();
        let _ = asr.transcribe_pcm16(&pcm);
        let asr_ms = t_asr.elapsed().as_secs_f64() * 1000.0;
        lines.push(format!(
            "| Rust ort SenseVoice int8 ONNX | {:.2} ms / 1s audio | Pure Rust 80-dim Fbank + LFR + CMVN + CTC |",
            asr_ms
        ));
    } else {
        lines.push("| Rust ort SenseVoice int8 ONNX | N/A | sensevoice_int8.onnx not installed |".to_string());
    }

    // 7. In-Memory Hybrid Timeline Search (500 entries) & O(1) Local Macro Lookup
    let tmp_mem = std::env::temp_dir().join("yu_bench_memory_500.jsonl");
    let _ = fs::remove_file(&tmp_mem);
    for i in 0..500 {
        let _ = append_memory_entry(
            &tmp_mem,
            &format!("Window-{i}"),
            &format!("顺丰快递单号 SF100{i} 状态更新"),
            "历史记录",
            vec![0.5, 0.5, 0.0],
        );
    }
    let _ = search_memory(&tmp_mem, "查一下顺丰快递单号 SF100420", None, Some(120), 5);
    let t_mem = Instant::now();
    let mut mem_hits = 0usize;
    for _ in 0..100 {
        mem_hits = search_memory(&tmp_mem, "查一下顺丰快递单号 SF100420", None, Some(120), 5).len();
    }
    let mem_ms = (t_mem.elapsed().as_secs_f64() * 1000.0) / 100.0;
    let _ = fs::remove_file(&tmp_mem);
    lines.push(format!(
        "| In-Memory Timeline Search (500 rows) | {:.4} ms | hits={}, zero disk I/O & zero JSON parse |",
        mem_ms, mem_hits
    ));

    let tmp_macro = std::env::temp_dir().join("yu_bench_macros.json");
    let acts = vec!["click 640 360".to_string()];
    record_macro_success(&tmp_macro, "bench_macro", &acts);
    record_macro_success(&tmp_macro, "bench_macro", &acts);
    let _ = match_local_macro(&tmp_macro, "bench_macro", 2);
    let t_mac = Instant::now();
    let mut hit = None;
    for _ in 0..200 {
        hit = match_local_macro(&tmp_macro, "bench_macro", 2);
    }
    let mac_ms = (t_mac.elapsed().as_secs_f64() * 1000.0) / 200.0;
    let _ = fs::remove_file(&tmp_macro);
    lines.push(format!(
        "| In-Memory O(1) Macro Match | {:.4} ms | matched={} |",
        mac_ms,
        hit.is_some()
    ));

    let report = lines.join("\n") + "\n";
    if let Some(path) = out_file {
        let _ = fs::write(path, &report);
    }
    print!("{report}");
}

fn jpeg_to_gray_grid(jpg: &[u8]) -> Option<([i16; GRID_W * GRID_H], u32, u32)> {
    let img = image::load_from_memory(jpg).ok()?.to_luma8();
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let mut grid = [0i16; GRID_W * GRID_H];
    for gy in 0..GRID_H {
        let sy = ((gy * h as usize) / GRID_H).min(h as usize - 1) as u32;
        for gx in 0..GRID_W {
            let sx = ((gx * w as usize) / GRID_W).min(w as usize - 1) as u32;
            grid[gy * GRID_W + gx] = img.get_pixel(sx, sy)[0] as i16;
        }
    }
    Some((grid, w, h))
}

pub fn run_click_replay_eval(events_path: &Path, out_file: Option<&Path>) {
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
    let t0 = Instant::now();
    let raw = match fs::read_to_string(events_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Failed to read {}: {e}", events_path.display());
            return;
        }
    };
    let base_dir = events_path.parent().unwrap_or_else(|| Path::new("."));
    let events: Vec<Value> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect();

    #[derive(Clone)]
    struct ClickEpisode {
        ts: f64,
        ts_str: String,
        verb: String,
        xy: Option<(f64, f64)>,
        pre_file: Option<String>,
        post_file: Option<String>,
        pre_age_ms: f64,
        user_before: String,
        user_after: String,
        neg_user: bool,
        repeat_retry: bool,
        no_visual_change: Option<bool>,
    }

    let neg_cues = [
        "错", "偏", "点没", "没点", "别动", "别抢", "算了", "不对", "不行", "蠢蛋", "撤回",
    ];
    let mut episodes: Vec<ClickEpisode> = Vec::new();
    let mut last_shot: Option<(f64, Option<String>)> = None;
    let mut last_user = String::new();

    for (idx, ev) in events.iter().enumerate() {
        let kind = ev.get("kind").and_then(Value::as_str).unwrap_or("");
        if kind == "screenshot" {
            let ts = ev.get("ts").and_then(Value::as_f64).unwrap_or(0.0);
            let file = ev.get("file").and_then(Value::as_str).map(str::to_string);
            last_shot = Some((ts, file));
            continue;
        }
        if kind == "user_input" {
            last_user = ev
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            continue;
        }
        if kind != "fast_action" {
            continue;
        }
        let Some(results) = ev.get("results").and_then(Value::as_array) else {
            continue;
        };
        let ev_ts = ev.get("ts").and_then(Value::as_f64).unwrap_or(0.0);
        let ev_ts_str = ev
            .get("ts_str")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        for r in results {
            let verb = r
                .get("verb")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(
                verb.as_str(),
                "click" | "double_click" | "right_click" | "click_element"
            ) {
                continue;
            }
            let xy = r.get("args").and_then(|a| {
                Some((a.get("x")?.as_f64()?, a.get("y")?.as_f64()?))
            });
            let mut post_file: Option<String> = None;
            let mut user_after = String::new();
            for nxt in events.iter().skip(idx + 1).take(12) {
                let nk = nxt.get("kind").and_then(Value::as_str).unwrap_or("");
                if nk == "screenshot" && post_file.is_none() {
                    post_file = nxt.get("file").and_then(Value::as_str).map(str::to_string);
                } else if nk == "user_input" && user_after.is_empty() {
                    user_after = nxt
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                }
            }
            let (pre_age_ms, pre_file) = match &last_shot {
                Some((sts, f)) => (((ev_ts - *sts) * 1000.0).max(0.0), f.clone()),
                None => (0.0, None),
            };
            let neg_user = neg_cues.iter().any(|c| user_after.contains(c));
            episodes.push(ClickEpisode {
                ts: ev_ts,
                ts_str: ev_ts_str.clone(),
                verb,
                xy,
                pre_file,
                post_file,
                pre_age_ms,
                user_before: last_user.clone(),
                user_after,
                neg_user,
                repeat_retry: false,
                no_visual_change: None,
            });
        }
    }

    // Mark repeated same-spot retry clicks within 15s
    for i in 0..episodes.len() {
        if let Some((x1, y1)) = episodes[i].xy {
            for j in (i + 1)..episodes.len() {
                if episodes[j].ts - episodes[i].ts > 15.0 {
                    break;
                }
                if episodes[j].verb == episodes[i].verb {
                    if let Some((x2, y2)) = episodes[j].xy {
                        if ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt() <= 24.0 {
                            episodes[i].repeat_retry = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    let mut ocr_cache: HashMap<String, Vec<OcrMarker>> = HashMap::new();
    let mut grid_cache: HashMap<String, ([i16; GRID_W * GRID_H], u32, u32)> = HashMap::new();

    let mut with_frames = 0usize;
    let mut coord_with_frames = 0usize;
    let mut total_suspected = 0usize;
    let mut total_neg_user = 0usize;
    let mut total_repeat = 0usize;
    let mut total_no_change = 0usize;

    let mut stale_blocked_total = 0usize;
    let mut stale_blocked_suspected = 0usize;
    let mut stale_blocked_neg = 0usize;
    let mut stale_blocked_normal = 0usize;

    let mut ocr_snapped_total = 0usize;
    let mut ocr_snapped_suspected = 0usize;
    let mut ocr_snapped_no_change = 0usize;
    let mut ocr_shift_sum = 0.0f64;
    let mut click_text_hits = 0usize;
    let mut click_text_candidates = 0usize;
    let mut samples: Vec<Value> = Vec::new();

    for ep in &mut episodes {
        let mut pre_markers: Option<&Vec<OcrMarker>> = None;
        if let Some(ref pf) = ep.pre_file {
            let full_pre = base_dir.join(pf);
            if full_pre.exists() {
                with_frames += 1;
                if let Entry::Vacant(vac) = ocr_cache.entry(pf.clone()) {
                    if let Ok(bytes) = fs::read(&full_pre) {
                        let markers = extract_som_markers_from_jpeg(&bytes, 48);
                        if let Some(g) = jpeg_to_gray_grid(&bytes) {
                            grid_cache.insert(pf.clone(), g);
                        }
                        vac.insert(markers);
                    }
                }
                pre_markers = ocr_cache.get(pf);

                if let Some(ref postf) = ep.post_file {
                    let full_post = base_dir.join(postf);
                    if full_post.exists() {
                        if let Entry::Vacant(vac) = grid_cache.entry(postf.clone()) {
                            if let Ok(bytes) = fs::read(&full_post) {
                                if let Some(g) = jpeg_to_gray_grid(&bytes) {
                                    vac.insert(g);
                                }
                            }
                        }
                        if let (Some((g1, w1, h1)), Some((g2, _, _))) =
                            (grid_cache.get(pf), grid_cache.get(postf))
                        {
                            let (ratio, _) = compute_grid_diff(Some(g1), g2, *w1, *h1);
                            let no_chg = ratio < 0.008;
                            ep.no_visual_change = Some(no_chg);
                            if no_chg {
                                total_no_change += 1;
                            }
                        }
                    }
                }
            }
        }

        let suspected = ep.neg_user || ep.repeat_retry;
        if suspected {
            total_suspected += 1;
        }
        if ep.neg_user {
            total_neg_user += 1;
        }
        if ep.repeat_retry {
            total_repeat += 1;
        }

        let stale_blocked = ep.pre_age_ms > STALE_CLICK_MAX_AGE_MS as f64;
        if stale_blocked {
            stale_blocked_total += 1;
            if suspected {
                stale_blocked_suspected += 1;
            } else {
                stale_blocked_normal += 1;
            }
            if ep.neg_user {
                stale_blocked_neg += 1;
            }
        }

        if let (Some((x, y)), Some(markers)) = (ep.xy, pre_markers) {
            coord_with_frames += 1;
            let snapped = snap_point_to_marker(markers, x, y, OCR_SNAP_MAX_DIST_PX);
            if let Some(m) = snapped {
                let shift = ((m.cx as f64 - x).powi(2) + (m.cy as f64 - y).powi(2)).sqrt();
                if shift >= 2.0 {
                    ocr_snapped_total += 1;
                    ocr_shift_sum += shift;
                    if suspected {
                        ocr_snapped_suspected += 1;
                    }
                    if ep.no_visual_change == Some(true) {
                        ocr_snapped_no_change += 1;
                    }
                    if samples.len() < 15 {
                        samples.push(json!({
                            "ts": ep.ts_str,
                            "verb": ep.verb,
                            "orig": [x, y],
                            "snapped_to": m.text,
                            "anchor": [m.cx, m.cy],
                            "shift_px": (shift * 10.0).round() / 10.0,
                            "pre_age_ms": ep.pre_age_ms.round(),
                            "stale_blocked": stale_blocked,
                            "suspected_misclick": suspected,
                            "no_visual_change": ep.no_visual_change,
                            "user_before": ep.user_before,
                            "user_after": ep.user_after,
                        }));
                    }
                }
            }
            // Also check click_text matchability when user gave a short target phrase (2..6 chars)
            let ub = ep.user_before.trim();
            let uc = ub.chars().count();
            if (2..=6).contains(&uc) {
                click_text_candidates += 1;
                if find_marker_by_text(markers, ub, Some((x, y))).is_some() {
                    click_text_hits += 1;
                }
            }
        }
    }

    let total = episodes.len();
    let baseline_misclick_rate = if total > 0 {
        (total_suspected as f64 / total as f64) * 100.0
    } else {
        0.0
    };
    let remaining_total = total.saturating_sub(stale_blocked_total);
    let remaining_suspected = total_suspected.saturating_sub(stale_blocked_suspected);
    let post_stale_misclick_rate = if remaining_total > 0 {
        (remaining_suspected as f64 / remaining_total as f64) * 100.0
    } else {
        0.0
    };
    let avg_shift_px = if ocr_snapped_total > 0 {
        ocr_shift_sum / ocr_snapped_total as f64
    } else {
        0.0
    };

    let report = json!({
        "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0).round(),
        "events_total": events.len(),
        "clicks_total": total,
        "clicks_with_frames": with_frames,
        "coord_clicks_with_frames": coord_with_frames,
        "unique_frames_ocred": ocr_cache.len(),
        "thresholds": {
            "stale_max_age_ms": STALE_CLICK_MAX_AGE_MS,
            "ocr_snap_max_dist_px": OCR_SNAP_MAX_DIST_PX,
        },
        "baseline": {
            "suspected_misclicks": total_suspected,
            "neg_user_cues": total_neg_user,
            "repeat_retries": total_repeat,
            "no_visual_change_on_framed": total_no_change,
            "suspected_misclick_rate_pct": (baseline_misclick_rate * 100.0).round() / 100.0,
        },
        "stale_guard": {
            "blocked_total": stale_blocked_total,
            "blocked_suspected_misclicks": stale_blocked_suspected,
            "blocked_neg_user": stale_blocked_neg,
            "blocked_normal_clicks": stale_blocked_normal,
            "remaining_clicks": remaining_total,
            "remaining_suspected_misclicks": remaining_suspected,
            "post_guard_misclick_rate_pct": (post_stale_misclick_rate * 100.0).round() / 100.0,
        },
        "ocr_anchor": {
            "snapped_total": ocr_snapped_total,
            "snapped_on_suspected_misclicks": ocr_snapped_suspected,
            "snapped_on_no_visual_change": ocr_snapped_no_change,
            "avg_shift_px": (avg_shift_px * 10.0).round() / 10.0,
            "short_user_phrase_candidates": click_text_candidates,
            "click_text_direct_hits": click_text_hits,
        },
        "ocr_snap_samples": samples,
    });

    let out_str = serde_json::to_string_pretty(&report).unwrap_or_default();
    if let Some(path) = out_file {
        let _ = fs::write(path, &out_str);
    }
    println!("{out_str}");
}
