use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

use image::{codecs::jpeg::JpegEncoder, ColorType, RgbImage};
use windows::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};

use crate::dxgi_capture::{capture_screen_with_fallback, DxgiScreenCapturer};
use crate::macro_engine::{match_local_macro, record_macro_success};
use crate::ort_engine::{RustDinov2Verifier, RustSenseVoiceAsr, RustSileroVad};
use crate::win_uia::capture_foreground_uia_anchors;
use crate::winrt_ocr::extract_som_markers_from_jpeg;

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

    let mut lines: Vec<String> = Vec::new();
    lines.push("# yu-control Native Rust Benchmark Report".to_string());
    lines.push(String::new());
    lines.push("| Subsystem | Metric / Latency | Details |".to_string());
    lines.push("| --- | --- | --- |".to_string());

    // 1. DXGI / GDI Screen Capture
    let mut slot: Option<DxgiScreenCapturer> = None;
    let _ = capture_screen_with_fallback(&mut slot, "primary", 0, 1280, 62);
    let t0 = Instant::now();
    let cap_res = capture_screen_with_fallback(&mut slot, "primary", 0, 1280, 62);
    let cap_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (frame_jpg, frame_map) = match cap_res {
        Ok(fr) => {
            lines.push(format!(
                "| Screen Capture ({}) | {:.2} ms | {}x{}, JPEG {:.1} KB |",
                fr.backend.to_uppercase(),
                cap_ms,
                fr.mapping.frame_w,
                fr.mapping.frame_h,
                fr.jpeg_bytes.len() as f64 / 1024.0
            ));
            (fr.jpeg_bytes, fr.mapping)
        }
        Err(e) => {
            lines.push(format!("| Screen Capture | ERR | {e} |"));
            return;
        }
    };

    // 2. Native Rust IUIAutomation
    let t_uia = Instant::now();
    let uia = capture_foreground_uia_anchors(frame_map, 32, 120);
    let uia_ms = t_uia.elapsed().as_secs_f64() * 1000.0;
    lines.push(format!(
        "| Rust IUIAutomation Tree | {:.2} ms | {} interactive controls extracted |",
        uia_ms,
        uia.len()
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

    // 7. Local Macro Zero-VLM Lookup
    let tmp_macro = std::env::temp_dir().join("yu_bench_macros.json");
    let acts = vec!["click 640 360".to_string()];
    record_macro_success(&tmp_macro, "bench_macro", &acts);
    record_macro_success(&tmp_macro, "bench_macro", &acts);
    let t_mac = Instant::now();
    let hit = match_local_macro(&tmp_macro, "bench_macro", 2);
    let mac_ms = t_mac.elapsed().as_secs_f64() * 1000.0;
    let _ = fs::remove_file(&tmp_macro);
    lines.push(format!(
        "| Local Macro Zero-VLM Match | {:.3} ms | matched={} |",
        mac_ms,
        hit.is_some()
    ));

    let report = lines.join("\n") + "\n";
    if let Some(path) = out_file {
        let _ = fs::write(path, &report);
    }
    print!("{report}");
}
