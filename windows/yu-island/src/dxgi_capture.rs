use std::io::Cursor;
use std::sync::{Arc, Mutex, OnceLock};

use image::codecs::jpeg::JpegEncoder;
use image::{ColorType, RgbImage};
use windows::core::Interface;
use windows::Win32::Foundation::{HMODULE, HWND, RECT};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
    D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
    D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter, IDXGIDevice, IDXGIFactory1, IDXGIOutput1,
    IDXGIOutputDuplication, IDXGIResource, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
};
use windows::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC,
    SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, HGDIOBJ, SRCCOPY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, GetSystemMetrics, GetWindowRect, IsIconic, SM_CXSCREEN,
    SM_CXVIRTUALSCREEN, SM_CYSCREEN, SM_CYVIRTUALSCREEN,
};

use crate::win_input::FrameMapping;

pub const GRID_W: usize = 64;
pub const GRID_H: usize = 36;

/// `DXGI_FORMAT_R16G16B16A16_FLOAT` raw enum discriminant (`10`) emitted by Windows HDR scRGB desktops.
const DXGI_FORMAT_R16G16B16A16_FLOAT_RAW: i32 = 10;

/// Pure integer bit-manipulation IEEE 754 binary16 (`half`) to `f32` decoder.
/// Safely maps `NaN` / `-Inf` to `0.0` and clamps `+Inf` to `65504.0` (max finite `f16`).
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 0x0001);
    let exp = u32::from((bits >> 10) & 0x001F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        // Subnormal binary16: shift until leading 1 reaches implicit bit 10 (0x0400).
        let shift = mant.leading_zeros() - 21;
        let norm_mant = (mant << shift) & 0x03FF;
        let f32_exp = 113 - shift;
        return f32::from_bits((sign << 31) | (f32_exp << 23) | (norm_mant << 13));
    }

    if exp == 0x1F {
        if mant != 0 || sign != 0 {
            return 0.0;
        }
        return 65504.0;
    }

    let f32_exp = exp + 112;
    f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
}

/// Tonemap linear Windows scRGB (`1.0` = 80-nit SDR white, typical HDR desktop `0.0..=6.0`)
/// to sRGB `u8` (`0..=255`). Preserves exact SDR linearity on `0.0..=0.8` and applies a C1-continuous
/// extended Reinhard knee roll-off above `0.8` so HDR highlights compress smoothly without clipping.
pub fn tonemap_scrgb_to_srgb_u8(linear: f32) -> u8 {
    const KNEE: f32 = 0.8;
    const HEADROOM: f32 = 1.0 - KNEE; // 0.2
    const HDR_WHITE_CEIL: f32 = 6.0; // 480 nits peak roll-off ceiling
    const U_MAX: f32 = (HDR_WHITE_CEIL - KNEE) / HEADROOM; // 26.0
    const U_MAX_SQ: f32 = U_MAX * U_MAX;

    if !linear.is_finite() || linear <= 0.0 {
        return 0;
    }

    let mapped = if linear <= KNEE {
        linear
    } else {
        let u = (linear - KNEE) / HEADROOM;
        let compressed = (u * (1.0 + u / U_MAX_SQ)) / (1.0 + u);
        (KNEE + HEADROOM * compressed).min(1.0)
    };

    let srgb = if mapped <= 0.003_130_8 {
        mapped * 12.92
    } else {
        1.055 * mapped.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn hdr_scrgb_srgb_lut() -> &'static [u8; 65536] {
    static LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = Vec::with_capacity(65536);
        for bits in 0..=u16::MAX {
            table.push(tonemap_scrgb_to_srgb_u8(f16_bits_to_f32(bits)));
        }
        table
            .into_boxed_slice()
            .try_into()
            .expect("65536-entry HDR scRGB->sRGB LUT")
    })
}

/// Zero-float O(1) LUT converter from `DXGI_FORMAT_R16G16B16A16_FLOAT` (8 bytes/pixel little-endian scRGB)
/// to tightly-packed `BGRA8` sRGB (4 bytes/pixel `[B, G, R, 255]`), inspired by `divemakeup` `hdr_lut.go`.
pub fn convert_rgba16f_scrgb_to_bgra8(src_bytes: &[u8]) -> Vec<u8> {
    let lut = hdr_scrgb_srgb_lut();
    let (pixels, _remainder) = src_bytes.as_chunks::<8>();
    let mut out = Vec::with_capacity(pixels.len() * 4);
    for px in pixels {
        let r_bits = u16::from_le_bytes([px[0], px[1]]);
        let g_bits = u16::from_le_bytes([px[2], px[3]]);
        let b_bits = u16::from_le_bytes([px[4], px[5]]);
        out.extend_from_slice(&[
            lut[usize::from(b_bits)],
            lut[usize::from(g_bits)],
            lut[usize::from(r_bits)],
            255,
        ]);
    }
    out
}

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub jpeg_bytes: Vec<u8>,
    /// Downscaled BGRA8 buffer matching `(mapping.frame_w, mapping.frame_h)` for zero-decode WinRT OCR.
    pub bgra_bytes: Vec<u8>,
    pub mapping: FrameMapping,
    pub gray_grid: [i16; GRID_W * GRID_H],
    pub backend: &'static str,
}

#[allow(dead_code)]
pub fn pack_media_packet(kind: u8, elapsed_s: f64, seq: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(13 + payload.len());
    out.push(kind);
    out.extend_from_slice(&elapsed_s.max(0.0).to_be_bytes());
    out.extend_from_slice(&seq.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

pub fn compute_grid_diff(
    prev: Option<&[i16; GRID_W * GRID_H]>,
    curr: &[i16; GRID_W * GRID_H],
    frame_w: u32,
    frame_h: u32,
) -> (f64, [u32; 4]) {
    let Some(p) = prev else {
        return (1.0, [0, 0, frame_w, frame_h]);
    };
    let mut changed = 0usize;
    let mut min_gx = GRID_W;
    let mut min_gy = GRID_H;
    let mut max_gx = 0usize;
    let mut max_gy = 0usize;

    // Skip row 0 (taskbar/top clock) so clock ticks do not trigger proactive screen watch
    for gy in 1..GRID_H {
        for gx in 0..GRID_W {
            let idx = gy * GRID_W + gx;
            if (p[idx] - curr[idx]).abs() >= 15 {
                changed += 1;
                min_gx = min_gx.min(gx);
                min_gy = min_gy.min(gy);
                max_gx = max_gx.max(gx);
                max_gy = max_gy.max(gy);
            }
        }
    }
    if changed == 0 {
        return (0.0, [0, 0, 0, 0]);
    }
    let ratio = (changed as f64) / (((GRID_H - 1) * GRID_W) as f64);
    let rx = ((min_gx * frame_w as usize) / GRID_W) as u32;
    let ry = ((min_gy * frame_h as usize) / GRID_H) as u32;
    let rw = (((max_gx - min_gx + 1) * frame_w as usize) / GRID_W).max(1) as u32;
    let rh = (((max_gy - min_gy + 1) * frame_h as usize) / GRID_H).max(1) as u32;
    (ratio, [rx, ry, rw, rh])
}

/// Compute fraction of changed cells (`|delta| >= 15`) inside a local box centered at `center`
/// with half-size `half_extents` (in frame pixel coordinates), matching SayHand's ±60×±40 pre-click check.
#[allow(dead_code)]
pub fn compute_local_region_diff(
    prev: &[i16; GRID_W * GRID_H],
    curr: &[i16; GRID_W * GRID_H],
    frame_size: (u32, u32),
    center: (f64, f64),
    half_extents: (f64, f64),
) -> f64 {
    let fw = frame_size.0.max(1) as f64;
    let fh = frame_size.1.max(1) as f64;
    let x0 = (center.0 - half_extents.0).clamp(0.0, fw - 1.0);
    let x1 = (center.0 + half_extents.0).clamp(0.0, fw - 1.0);
    let y0 = (center.1 - half_extents.1).clamp(0.0, fh - 1.0);
    let y1 = (center.1 + half_extents.1).clamp(0.0, fh - 1.0);

    let gx0 = ((x0 / fw) * GRID_W as f64).floor() as usize;
    let gx1 = (((x1 / fw) * GRID_W as f64).floor() as usize).min(GRID_W - 1);
    let gy0 = ((y0 / fh) * GRID_H as f64).floor() as usize;
    let gy1 = (((y1 / fh) * GRID_H as f64).floor() as usize).min(GRID_H - 1);

    let mut total = 0usize;
    let mut changed = 0usize;
    for gy in gy0..=gy1 {
        for gx in gx0..=gx1 {
            let idx = gy * GRID_W + gx;
            total += 1;
            if (prev[idx] - curr[idx]).abs() >= 15 {
                changed += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        (changed as f64) / (total as f64)
    }
}

pub struct DxgiScreenCapturer {
    output_index: u32,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    dupl: IDXGIOutputDuplication,
    staging: Option<(u32, u32, i32, ID3D11Texture2D)>,
    bounds: (i32, i32, i32, i32),
    cached_bgra: Option<(u32, u32, Vec<u8>)>,
    cached_encoded: Option<((u32, u8), Arc<CapturedFrame>)>,
}

impl DxgiScreenCapturer {
    pub fn new(output_index: u32) -> Result<Self, String> {
        unsafe {
            let mut dev_opt: Option<ID3D11Device> = None;
            let mut ctx_opt: Option<ID3D11DeviceContext> = None;
            D3D11CreateDevice(
                None::<&IDXGIAdapter>,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut dev_opt),
                None,
                Some(&mut ctx_opt),
            )
            .map_err(|e| format!("D3D11CreateDevice failed: {e}"))?;

            let device = dev_opt.ok_or_else(|| "D3D11 device missing".to_string())?;
            let context = ctx_opt.ok_or_else(|| "D3D11 context missing".to_string())?;
            let dxgi_dev: IDXGIDevice = device
                .cast()
                .map_err(|e| format!("Query IDXGIDevice failed: {e}"))?;
            let adapter = dxgi_dev
                .GetAdapter()
                .map_err(|e| format!("GetAdapter failed: {e}"))?;
            let output = adapter
                .EnumOutputs(output_index)
                .map_err(|e| format!("EnumOutputs({output_index}) failed: {e}"))?;
            let desc = output
                .GetDesc()
                .map_err(|e| format!("IDXGIOutput::GetDesc failed: {e}"))?;
            let rc = desc.DesktopCoordinates;
            let bw = (rc.right - rc.left).max(1);
            let bh = (rc.bottom - rc.top).max(1);
            let output1: IDXGIOutput1 = output
                .cast()
                .map_err(|e| format!("Query IDXGIOutput1 failed: {e}"))?;
            let dupl = output1
                .DuplicateOutput(&device)
                .map_err(|e| format!("DuplicateOutput failed: {e}"))?;

            Ok(Self {
                output_index,
                device,
                context,
                dupl,
                staging: None,
                bounds: (rc.left, rc.top, bw, bh),
                cached_bgra: None,
                cached_encoded: None,
            })
        }
    }

    pub fn output_index(&self) -> u32 {
        self.output_index
    }

    pub fn grab_frame_arc(
        &mut self,
        max_edge: u32,
        jpeg_quality: u8,
    ) -> Result<Arc<CapturedFrame>, String> {
        let cache_key = (max_edge.clamp(320, 3840), jpeg_quality.clamp(30, 95));
        unsafe {
            let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut res_opt: Option<IDXGIResource> = None;
            // 已经持有热缓存帧时，0ms 非阻塞探测新脏帧，静止桌面无需干等 35ms 超时
            let wait_ms = if self.cached_encoded.is_some() { 0 } else { 20 };
            match self.dupl.AcquireNextFrame(wait_ms, &mut info, &mut res_opt) {
                Ok(()) => {
                    let result = (|| -> Result<CapturedFrame, String> {
                        let res = res_opt.take().ok_or_else(|| "DXGI resource empty".to_string())?;
                        let tex: ID3D11Texture2D = res
                            .cast()
                            .map_err(|e| format!("Cast ID3D11Texture2D failed: {e}"))?;
                        let mut desc = D3D11_TEXTURE2D_DESC::default();
                        tex.GetDesc(&mut desc);
                        let w = desc.Width.max(1);
                        let h = desc.Height.max(1);
                        let is_hdr_rgba16f = desc.Format.0 == DXGI_FORMAT_R16G16B16A16_FLOAT_RAW;
                        let target_format = if is_hdr_rgba16f {
                            desc.Format
                        } else {
                            DXGI_FORMAT_B8G8R8A8_UNORM
                        };

                        let need_staging = match &self.staging {
                            Some((sw, sh, sfmt, _)) => {
                                *sw != w || *sh != h || *sfmt != target_format.0
                            }
                            None => true,
                        };
                        if need_staging {
                            let sdesc = D3D11_TEXTURE2D_DESC {
                                Width: w,
                                Height: h,
                                MipLevels: 1,
                                ArraySize: 1,
                                Format: target_format,
                                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                                Usage: D3D11_USAGE_STAGING,
                                BindFlags: 0,
                                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                                MiscFlags: 0,
                            };
                            let mut st_opt: Option<ID3D11Texture2D> = None;
                            self.device
                                .CreateTexture2D(&sdesc, None, Some(&mut st_opt))
                                .map_err(|e| format!("CreateTexture2D staging failed: {e}"))?;
                            self.staging = Some((
                                w,
                                h,
                                target_format.0,
                                st_opt.ok_or_else(|| "staging texture null".to_string())?,
                            ));
                        }

                        let Some((_, _, _, ref staging_tex)) = self.staging else {
                            return Err("staging texture uninitialized".to_string());
                        };
                        self.context.CopyResource(staging_tex, &tex);

                        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                        self.context
                            .Map(staging_tex, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                            .map_err(|e| format!("Context::Map failed: {e}"))?;

                        let pitch = mapped.RowPitch as usize;
                        let src_base = mapped.pData as *const u8;
                        if is_hdr_rgba16f {
                            let hdr_row_bytes = (w as usize) * 8;
                            if pitch < hdr_row_bytes || src_base.is_null() {
                                self.context.Unmap(staging_tex, 0);
                                return Err(
                                    "Invalid mapped RowPitch for RGBA16F staging texture".to_string()
                                );
                            }
                            let mut raw_rgba16f = vec![0u8; hdr_row_bytes * (h as usize)];
                            for y in 0..(h as usize) {
                                let src_row =
                                    std::slice::from_raw_parts(src_base.add(y * pitch), hdr_row_bytes);
                                raw_rgba16f[y * hdr_row_bytes..(y + 1) * hdr_row_bytes]
                                    .copy_from_slice(src_row);
                            }
                            self.context.Unmap(staging_tex, 0);
                            let bgra = convert_rgba16f_scrgb_to_bgra8(&raw_rgba16f);
                            let encoded = encode_bgra_to_frame(
                                &bgra,
                                w,
                                h,
                                self.bounds,
                                cache_key.0,
                                cache_key.1,
                                "dxgi",
                            )?;
                            self.cached_bgra = Some((w, h, bgra));
                            Ok(encoded)
                        } else {
                            let row_bytes = (w as usize) * 4;
                            if pitch < row_bytes || src_base.is_null() {
                                self.context.Unmap(staging_tex, 0);
                                return Err(
                                    "Invalid mapped RowPitch for BGRA8 staging texture".to_string()
                                );
                            }
                            // 直接在 Mapped GPU 步进指针上单遍融合下采样，省去 4K 屏 33MB 中间缓冲分配与拷贝
                            let encoded_res = encode_strided_bgra_to_frame(
                                src_base,
                                pitch,
                                w,
                                h,
                                self.bounds,
                                cache_key.0,
                                cache_key.1,
                                "dxgi",
                            );
                            self.context.Unmap(staging_tex, 0);
                            self.cached_bgra = None;
                            encoded_res
                        }
                    })();

                    let _ = self.dupl.ReleaseFrame();
                    let encoded = Arc::new(result?);
                    self.cached_encoded = Some((cache_key, encoded.clone()));
                    Ok(encoded)
                }
                Err(err) if err.code() == DXGI_ERROR_WAIT_TIMEOUT => {
                    if let Some((k, ref arc_fr)) = self.cached_encoded {
                        if k == cache_key {
                            return Ok(arc_fr.clone());
                        }
                    }
                    if let Some((w, h, ref bgra)) = self.cached_bgra {
                        let encoded = Arc::new(encode_bgra_to_frame(
                            bgra,
                            w,
                            h,
                            self.bounds,
                            cache_key.0,
                            cache_key.1,
                            "dxgi",
                        )?);
                        self.cached_encoded = Some((cache_key, encoded.clone()));
                        Ok(encoded)
                    } else {
                        let (bx, by, bw, bh) = self.bounds;
                        let (w, h, bgra) = grab_gdi_bgra(bx, by, bw, bh)?;
                        let encoded = Arc::new(encode_bgra_to_frame(
                            &bgra,
                            w,
                            h,
                            self.bounds,
                            cache_key.0,
                            cache_key.1,
                            "dxgi+gdi-seed",
                        )?);
                        self.cached_bgra = Some((w, h, bgra));
                        self.cached_encoded = Some((cache_key, encoded.clone()));
                        Ok(encoded)
                    }
                }
                Err(err) => Err(format!("DXGI AcquireNextFrame error: {err}")),
            }
        }
    }
}

pub fn foreground_window_bounds() -> Option<(i32, i32, i32, i32)> {
    unsafe {
        let hwnd: HWND = GetForegroundWindow();
        if hwnd.0.is_null() || IsIconic(hwnd).as_bool() {
            return None;
        }
        let mut rc = RECT::default();
        let dwm_ok = DwmGetWindowAttribute(
            hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            &mut rc as *mut RECT as *mut core::ffi::c_void,
            core::mem::size_of::<RECT>() as u32,
        )
        .is_ok();
        if (!dwm_ok || (rc.right - rc.left) < 80 || (rc.bottom - rc.top) < 80)
            && GetWindowRect(hwnd, &mut rc).is_err()
        {
            return None;
        }
        let w = rc.right - rc.left;
        let h = rc.bottom - rc.top;
        if w < 80 || h < 80 {
            return None;
        }
        let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
        let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
        if rc.left <= 0 && rc.top <= 0 && vw > 0 && vh > 0 && w >= vw && h >= vh {
            return None;
        }
        Some((rc.left, rc.top, w, h))
    }
}

pub fn query_dxgi_output_bounds(output_index: u32) -> (i32, i32, i32, i32) {
    unsafe {
        if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() {
            if let Ok(adapter) = factory.EnumAdapters(0) {
                if let Ok(output) = adapter.EnumOutputs(output_index) {
                    if let Ok(desc) = output.GetDesc() {
                        let rc = desc.DesktopCoordinates;
                        let bw = (rc.right - rc.left).max(1);
                        let bh = (rc.bottom - rc.top).max(1);
                        return (rc.left, rc.top, bw, bh);
                    }
                }
            }
        }
        (
            0,
            0,
            GetSystemMetrics(SM_CXSCREEN).max(640),
            GetSystemMetrics(SM_CYSCREEN).max(480),
        )
    }
}

static SHARED_DXGI_CAPTURER: OnceLock<Mutex<Option<DxgiScreenCapturer>>> = OnceLock::new();

/// 全局热态共享抓屏入口：复用常驻 D3D11/DXGI 管线与静止帧 Arc<CapturedFrame> 快照，避免每步重建 D3D11 设备。
pub fn capture_screen_shared(
    capture_mode: &str,
    capture_display: u32,
    max_edge: u32,
    jpeg_quality: u8,
) -> Result<Arc<CapturedFrame>, String> {
    let mutex = SHARED_DXGI_CAPTURER.get_or_init(|| Mutex::new(None));
    let mut slot = mutex.lock().unwrap_or_else(|e| e.into_inner());
    capture_screen_arc_with_fallback(&mut slot, capture_mode, capture_display, max_edge, jpeg_quality)
}

pub fn capture_screen_arc_with_fallback(
    dxgi_slot: &mut Option<DxgiScreenCapturer>,
    capture_mode: &str,
    capture_display: u32,
    max_edge: u32,
    jpeg_quality: u8,
) -> Result<Arc<CapturedFrame>, String> {
    let mode = capture_mode.trim().to_ascii_lowercase();
    if mode == "active_window" {
        if let Some((bx, by, bw, bh)) = foreground_window_bounds() {
            let (w, h, bgra) = grab_gdi_bgra(bx, by, bw, bh)?;
            return encode_bgra_to_frame(
                &bgra,
                w,
                h,
                (bx, by, bw, bh),
                max_edge,
                jpeg_quality,
                "gdi-window",
            )
            .map(Arc::new);
        }
    }

    let out_idx = if mode == "display" { capture_display } else { 0 };
    let recreate = match dxgi_slot {
        Some(cap) => cap.output_index() != out_idx,
        None => true,
    };
    if recreate {
        *dxgi_slot = DxgiScreenCapturer::new(out_idx).ok();
    }
    let mut target_bounds: Option<(i32, i32, i32, i32)> = None;
    if let Some(cap) = dxgi_slot.as_mut() {
        target_bounds = Some(cap.bounds);
        match cap.grab_frame_arc(max_edge, jpeg_quality) {
            Ok(frame) => {
                let is_black = frame.gray_grid.iter().all(|&v| v <= 2);
                if !is_black {
                    return Ok(frame);
                }
                if let Ok(frame2) = cap.grab_frame_arc(max_edge, jpeg_quality) {
                    if !frame2.gray_grid.iter().all(|&v| v <= 2) {
                        return Ok(frame2);
                    }
                }
            }
            Err(_) => {
                *dxgi_slot = None;
            }
        }
    }

    let (bx, by, bw, bh) = target_bounds.unwrap_or_else(|| query_dxgi_output_bounds(out_idx));
    let (w, h, bgra) = grab_gdi_bgra(bx, by, bw, bh)?;
    encode_bgra_to_frame(&bgra, w, h, (bx, by, bw, bh), max_edge, jpeg_quality, "gdi").map(Arc::new)
}

pub fn capture_screen_with_fallback(
    dxgi_slot: &mut Option<DxgiScreenCapturer>,
    capture_mode: &str,
    capture_display: u32,
    max_edge: u32,
    jpeg_quality: u8,
) -> Result<CapturedFrame, String> {
    capture_screen_arc_with_fallback(dxgi_slot, capture_mode, capture_display, max_edge, jpeg_quality)
        .map(|arc_fr| (*arc_fr).clone())
}

fn grab_gdi_bgra(bx: i32, by: i32, bw: i32, bh: i32) -> Result<(u32, u32, Vec<u8>), String> {
    let w = bw.max(1);
    let h = bh.max(1);
    unsafe {
        let hdc_screen = GetDC(None);
        if hdc_screen.0.is_null() {
            return Err("GetDC(None) returned null (desktop locked or UAC secure desktop)".into());
        }
        let hdc_mem = CreateCompatibleDC(Some(hdc_screen));
        if hdc_mem.0.is_null() {
            let _ = ReleaseDC(None, hdc_screen);
            return Err("CreateCompatibleDC failed".into());
        }

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: core::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut bits_ptr: *mut core::ffi::c_void = core::ptr::null_mut();
        let hbmp_res = CreateDIBSection(
            Some(hdc_mem),
            &bmi,
            DIB_RGB_COLORS,
            &mut bits_ptr,
            None,
            0,
        );
        let Ok(hbmp) = hbmp_res else {
            let _ = DeleteDC(hdc_mem);
            let _ = ReleaseDC(None, hdc_screen);
            return Err("CreateDIBSection failed".into());
        };

        let old_obj = SelectObject(hdc_mem, HGDIOBJ(hbmp.0));
        let blt_res = BitBlt(hdc_mem, 0, 0, w, h, Some(hdc_screen), bx, by, SRCCOPY);
        let total = (w as usize) * (h as usize) * 4;
        let out = if blt_res.is_ok() && !bits_ptr.is_null() {
            Ok((
                w as u32,
                h as u32,
                std::slice::from_raw_parts(bits_ptr as *const u8, total).to_vec(),
            ))
        } else {
            Err("BitBlt failed".into())
        };

        let _ = SelectObject(hdc_mem, old_obj);
        let _ = DeleteObject(HGDIOBJ(hbmp.0));
        let _ = DeleteDC(hdc_mem);
        let _ = ReleaseDC(None, hdc_screen);
        out
    }
}

/// Align scaled dimensions to a ViT patch grid (e.g. `factor = 28` for UI-TARS / Qwen-VL),
/// preserving aspect ratio, ensuring `>= factor` and `<= max_edge`.
pub fn align_to_patch_grid(w: u32, h: u32, max_edge: u32, factor: u32) -> (u32, u32) {
    let f = factor.max(1);
    let cap_aligned = (max_edge.max(f) / f) * f;
    let sw = w.max(1);
    let sh = h.max(1);
    let max_dim = sw.max(sh);

    let (scaled_w, scaled_h) = if max_dim > cap_aligned {
        let scale = (cap_aligned as f64) / (max_dim as f64);
        ((sw as f64) * scale, (sh as f64) * scale)
    } else {
        (sw as f64, sh as f64)
    };

    let snap = |val: f64| -> u32 {
        let units = (val / (f as f64)).round().max(1.0) as u32;
        units.saturating_mul(f).min(cap_aligned).max(f)
    };

    (snap(scaled_w), snap(scaled_h))
}

#[allow(clippy::too_many_arguments)]
unsafe fn encode_strided_bgra_to_frame(
    src_base: *const u8,
    pitch: usize,
    src_w: u32,
    src_h: u32,
    bounds: (i32, i32, i32, i32),
    max_edge: u32,
    jpeg_quality: u8,
    backend: &'static str,
) -> Result<CapturedFrame, String> {
    let cap_edge = max_edge.clamp(320, 3840);
    let (dst_w, dst_h) = align_to_patch_grid(src_w, src_h, cap_edge, 28);
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    let mut rgb = vec![0u8; dw * dh * 3];
    let mut bgra_scaled = vec![0u8; dw * dh * 4];
    let mut x_map: Vec<usize> = Vec::with_capacity(dw);
    for dx in 0..dw {
        x_map.push(((dx * sw) / dw) * 4);
    }

    for dy in 0..dh {
        let sy = (dy * sh) / dh;
        let src_row = src_base.add(sy * pitch);
        let dst_rgb_row = dy * dw * 3;
        let dst_bgra_row = dy * dw * 4;
        for (dx, &sx_off) in x_map.iter().enumerate() {
            let p = src_row.add(sx_off);
            let b = *p;
            let g = *p.add(1);
            let r = *p.add(2);
            let di_rgb = dst_rgb_row + dx * 3;
            let di_bgra = dst_bgra_row + dx * 4;
            rgb[di_rgb] = r;
            rgb[di_rgb + 1] = g;
            rgb[di_rgb + 2] = b;
            bgra_scaled[di_bgra] = b;
            bgra_scaled[di_bgra + 1] = g;
            bgra_scaled[di_bgra + 2] = r;
            bgra_scaled[di_bgra + 3] = 255;
        }
    }

    finish_encoded_frame(rgb, bgra_scaled, dst_w, dst_h, bounds, jpeg_quality, backend)
}

fn finish_encoded_frame(
    rgb: Vec<u8>,
    bgra_scaled: Vec<u8>,
    dst_w: u32,
    dst_h: u32,
    bounds: (i32, i32, i32, i32),
    jpeg_quality: u8,
    backend: &'static str,
) -> Result<CapturedFrame, String> {
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut grid = [0i16; GRID_W * GRID_H];
    for gy in 0..GRID_H {
        let dy = (gy * dh) / GRID_H;
        let row_off = dy * dw * 3;
        for gx in 0..GRID_W {
            let dx = (gx * dw) / GRID_W;
            let i = row_off + dx * 3;
            let r = rgb[i] as i32;
            let g = rgb[i + 1] as i32;
            let b = rgb[i + 2] as i32;
            grid[gy * GRID_W + gx] = ((r * 77 + g * 150 + b * 29) >> 8) as i16;
        }
    }

    let img = RgbImage::from_raw(dst_w, dst_h, rgb)
        .ok_or_else(|| "Failed to build RgbImage buffer".to_string())?;
    let mut jpeg_bytes = Vec::with_capacity((dw * dh) / 4);
    let mut cursor = Cursor::new(&mut jpeg_bytes);
    let mut enc = JpegEncoder::new_with_quality(&mut cursor, jpeg_quality.clamp(30, 95));
    enc.encode(img.as_raw(), dst_w, dst_h, ColorType::Rgb8.into())
        .map_err(|e| format!("JPEG encode failed: {e}"))?;

    Ok(CapturedFrame {
        jpeg_bytes,
        bgra_bytes: bgra_scaled,
        mapping: FrameMapping {
            frame_w: dst_w,
            frame_h: dst_h,
            bounds_x: bounds.0,
            bounds_y: bounds.1,
            bounds_w: bounds.2,
            bounds_h: bounds.3,
        },
        gray_grid: grid,
        backend,
    })
}

fn encode_bgra_to_frame(
    bgra: &[u8],
    src_w: u32,
    src_h: u32,
    bounds: (i32, i32, i32, i32),
    max_edge: u32,
    jpeg_quality: u8,
    backend: &'static str,
) -> Result<CapturedFrame, String> {
    let row_bytes = (src_w as usize).saturating_mul(4);
    let needed = row_bytes.saturating_mul(src_h as usize);
    if src_w == 0 || src_h == 0 || bgra.len() < needed {
        return Err("BGRA buffer smaller than dimensions".into());
    }
    unsafe {
        encode_strided_bgra_to_frame(
            bgra.as_ptr(),
            row_bytes,
            src_w,
            src_h,
            bounds,
            max_edge,
            jpeg_quality,
            backend,
        )
    }
}

pub type RoiRect = (u32, u32, u32, u32);

/// Zero-decode local ROI crop from an in-memory BGRA frame around `(cx, cy)` (LL-0.9 Phase 3 P1).
/// Returns `(jpeg_bytes, (x0, y0, crop_w, crop_h))` to cut vision upload bandwidth on fallback steps.
#[allow(dead_code)]
pub fn crop_roi_jpeg(
    bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    cx: i32,
    cy: i32,
    roi_size: u32,
    jpeg_quality: u8,
) -> Result<(Vec<u8>, RoiRect), String> {
    if frame_w == 0 || frame_h == 0 || bgra.len() < (frame_w as usize) * (frame_h as usize) * 4 {
        return Err("Invalid BGRA frame buffer for ROI crop".into());
    }
    let side = roi_size.clamp(64, frame_w.max(frame_h));
    let crop_w = side.min(frame_w);
    let crop_h = side.min(frame_h);
    let half_w = (crop_w / 2) as i32;
    let half_h = (crop_h / 2) as i32;
    let x0 = (cx - half_w).clamp(0, (frame_w - crop_w) as i32) as u32;
    let y0 = (cy - half_h).clamp(0, (frame_h - crop_h) as i32) as u32;

    let mut rgb = Vec::with_capacity((crop_w as usize) * (crop_h as usize) * 3);
    for row in 0..crop_h {
        let sy = (y0 + row) as usize;
        let row_off = sy * (frame_w as usize) * 4;
        for col in 0..crop_w {
            let sx = (x0 + col) as usize;
            let idx = row_off + sx * 4;
            rgb.push(bgra[idx + 2]);
            rgb.push(bgra[idx + 1]);
            rgb.push(bgra[idx]);
        }
    }
    let mut jpeg = Vec::with_capacity((crop_w as usize * crop_h as usize) / 4);
    let mut cursor = Cursor::new(&mut jpeg);
    let mut enc = JpegEncoder::new_with_quality(&mut cursor, jpeg_quality.clamp(35, 95));
    enc.encode(&rgb, crop_w, crop_h, ColorType::Rgb8.into())
        .map_err(|e| format!("ROI JPEG encode failed: {e}"))?;
    Ok((jpeg, (x0, y0, crop_w, crop_h)))
}

#[cfg(test)]
mod tests {
    use super::{
        capture_screen_with_fallback, compute_grid_diff, compute_local_region_diff, crop_roi_jpeg,
        encode_bgra_to_frame, pack_media_packet, GRID_H, GRID_W,
    };

    #[test]
    fn media_packet_header_matches_big_endian_protocol() {
        let pkt = pack_media_packet(1, 12.5, 7, b"abc");
        assert_eq!(pkt.len(), 16);
        assert_eq!(pkt[0], 1);
        assert_eq!(u32::from_be_bytes([pkt[9], pkt[10], pkt[11], pkt[12]]), 7);
        assert_eq!(&pkt[13..], b"abc");
    }

    #[test]
    fn dxgi_or_gdi_live_capture_produces_valid_jpeg() {
        let mut slot = None;
        let frame = match capture_screen_with_fallback(&mut slot, "primary", 0, 1280, 65) {
            Ok(f) => f,
            // Headless CI Session 0 lacks an interactive WinSta0 desktop DC; verify encoder path directly
            Err(_) => {
                let synthetic = vec![128u8; 640 * 360 * 4];
                encode_bgra_to_frame(&synthetic, 640, 360, (0, 0, 640, 360), 1280, 65, "synthetic")
                    .expect("synthetic BGRA encode")
            }
        };
        assert!(frame.jpeg_bytes.len() > 256);
        assert_eq!(&frame.jpeg_bytes[0..2], &[0xFF, 0xD8]);
        assert!(frame.mapping.frame_w > 0 && frame.mapping.frame_h <= 1280);

        let same = [42i16; GRID_W * GRID_H];
        let (ratio0, _) = compute_grid_diff(Some(&same), &same, 1280, 720);
        assert_eq!(ratio0, 0.0);
    }

    #[test]
    fn local_region_diff_detects_target_change_and_ignores_distant_motion() {
        let base = [100i16; GRID_W * GRID_H];
        let mut modified = base;
        // Change a patch near (640, 360) -> grid center (~32, 18)
        for gy in 16..=20 {
            for gx in 30..=34 {
                modified[gy * GRID_W + gx] = 200;
            }
        }
        let near_ratio = compute_local_region_diff(&base, &modified, (1280, 720), (640.0, 360.0), (60.0, 40.0));
        let far_ratio = compute_local_region_diff(&base, &modified, (1280, 720), (120.0, 100.0), (60.0, 40.0));
        assert!(near_ratio >= 0.5, "expected high local diff, got {near_ratio}");
        assert_eq!(far_ratio, 0.0);
    }

    #[test]
    fn roi_jpeg_crop_clamps_bounds_and_produces_valid_jpeg() {
        let bgra = vec![140u8; 640 * 360 * 4];
        let (jpg, (x0, y0, rw, rh)) = crop_roi_jpeg(&bgra, 640, 360, 10, 10, 256, 70).expect("roi crop");
        assert_eq!((x0, y0, rw, rh), (0, 0, 256, 256));
        assert_eq!(&jpg[0..2], &[0xFF, 0xD8]);
        assert!(jpg.len() > 128);
    }

    #[test]
    fn align_to_patch_grid_snaps_common_resolutions_to_28px_vit_grid() {
        use super::align_to_patch_grid;

        for (w, h) in [(1920u32, 1080u32), (2560, 1440), (3840, 2160)] {
            for max_edge in [1280u32, 1024, 1568] {
                let (aw, ah) = align_to_patch_grid(w, h, max_edge, 28);
                assert_eq!(aw % 28, 0, "width {aw} must be divisible by 28");
                assert_eq!(ah % 28, 0, "height {ah} must be divisible by 28");
                assert!(aw >= 28 && ah >= 28);
                assert!(aw <= max_edge && ah <= max_edge);
            }
        }
    }

    #[test]
    fn hdr_scrgb_f16_tonemap_preserves_sdr_and_rolls_off_highlights() {
        use super::{f16_bits_to_f32, tonemap_scrgb_to_srgb_u8};

        // Zero, negative, NaN, and +/-Inf handling
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(tonemap_scrgb_to_srgb_u8(0.0), 0);
        assert_eq!(tonemap_scrgb_to_srgb_u8(-1.5), 0);
        assert_eq!(f16_bits_to_f32(0x7E00), 0.0); // qNaN -> 0.0
        assert_eq!(f16_bits_to_f32(0xFC00), 0.0); // -Inf -> 0.0
        assert_eq!(f16_bits_to_f32(0x7C00), 65504.0); // +Inf -> 65504.0

        // SDR mid-gray (linear 0.5 -> sRGB ~188) and SDR white (linear 1.0 -> ~243)
        assert!((f16_bits_to_f32(0x3800) - 0.5).abs() < 1e-6);
        let mid_gray = tonemap_scrgb_to_srgb_u8(0.5);
        assert!((186..=190).contains(&mid_gray), "expected sRGB ~188, got {mid_gray}");

        assert!((f16_bits_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        let sdr_white = tonemap_scrgb_to_srgb_u8(1.0);
        assert!(sdr_white > mid_gray && sdr_white >= 238, "unexpected SDR white {sdr_white}");

        // HDR 4.0 (320 nits) rolls off smoothly above SDR white without clipping to 255 or crashing
        assert!((f16_bits_to_f32(0x4400) - 4.0).abs() < 1e-6);
        let hdr_highlight = tonemap_scrgb_to_srgb_u8(4.0);
        assert!(
            hdr_highlight > sdr_white && hdr_highlight < 255,
            "unexpected HDR 4.0 mapped byte {hdr_highlight}"
        );
        assert_eq!(tonemap_scrgb_to_srgb_u8(65504.0), 255);
    }

    #[test]
    fn rgba16f_scrgb_lut_converts_8byte_pixel_to_bgra8_channel_order() {
        use super::{convert_rgba16f_scrgb_to_bgra8, tonemap_scrgb_to_srgb_u8};

        // Construct 1 RGBA16F pixel: R = 1.0 (0x3C00), G = 0.5 (0x3800), B = 0.0 (0x0000), A = 4.0 (0x4400)
        let mut src = Vec::with_capacity(8);
        src.extend_from_slice(&0x3C00u16.to_le_bytes()); // R
        src.extend_from_slice(&0x3800u16.to_le_bytes()); // G
        src.extend_from_slice(&0x0000u16.to_le_bytes()); // B
        src.extend_from_slice(&0x4400u16.to_le_bytes()); // A

        let bgra = convert_rgba16f_scrgb_to_bgra8(&src);
        assert_eq!(bgra.len(), 4);
        assert_eq!(bgra[0], 0); // B (0.0 -> 0)
        assert_eq!(bgra[1], tonemap_scrgb_to_srgb_u8(0.5)); // G
        assert_eq!(bgra[2], tonemap_scrgb_to_srgb_u8(1.0)); // R
        assert_eq!(bgra[3], 255); // Opaque desktop alpha
    }
}
